"""Fuse PointPillars 3D boxes with 2D camera detections.

This is a conservative pilot tool. Existing LiDAR boxes are kept and annotated
with camera support. With ``--add-missed``, detections that have enough projected
LiDAR points produce low-confidence 3D candidates for manual CVAT review.

Example::

    python scripts/pp_fuse_2d.py --data Data-VF --pred out/seq01_filtered.json \
        --out out/seq01_fused.json --model yolo11n.pt --device cuda --add-missed
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import vf_d14, vf_qa  # noqa: E402
from vf_pp.core import VF_NAMES, SIZE_RANGE, bev_iou  # noqa: E402

COCO_TO_VF = {
    "person": "Pedestrian", "bicycle": "Cyclist", "motorcycle": "Cyclist",
    "car": "Car", "bus": "Bus", "truck": "Truck",
}
VF_TO_ID = {name: idx for idx, name in VF_NAMES.items()}


def image_bbox_from_box(box: dict, cam: dict) -> tuple[float, float, float, float] | None:
    pieces = vf_qa.project_box(box, cam)
    points = [p for piece in pieces for p in piece]
    if not points:
        return None
    u, v = np.asarray(points, dtype=np.float32).T
    width, height = cam["size"]
    return (float(np.clip(u.min(), 0, width)), float(np.clip(v.min(), 0, height)),
            float(np.clip(u.max(), 0, width)), float(np.clip(v.max(), 0, height)))


def iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter) if area_a + area_b > inter else 0.0


def project_points(points: np.ndarray, cam: dict) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized VF LiDAR -> camera projection; returns uv and valid mask."""
    xyz = np.asarray(points[:, :3], dtype=np.float64)
    t = np.asarray(cam["T"], dtype=np.float64)
    xc = xyz @ t[:3, :3].T + t[:3, 3]
    z = xc[:, 2]
    valid = z >= vf_qa.MIN_DEPTH
    a = np.zeros_like(z); b = np.zeros_like(z)
    a[valid], b[valid] = xc[valid, 0] / z[valid], xc[valid, 1] / z[valid]
    r2 = a * a + b * b
    valid &= r2 <= cam["r2max"]
    k1, k2, p1, p2, k3 = cam["D"]
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    ad = a * radial + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)
    bd = b * radial + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b
    k = np.asarray(cam["K"], dtype=np.float64)
    uv = np.column_stack((k[0, 0] * ad + k[0, 1] * bd + k[0, 2],
                          k[1, 1] * bd + k[1, 2]))
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] < cam["size"][0])
    valid &= (uv[:, 1] >= 0) & (uv[:, 1] < cam["size"][1])
    return uv, valid


def compatible(vf_label: str, camera_label: str) -> bool:
    return vf_label == camera_label or {vf_label, camera_label} <= {"Car", "Truck", "Bus"}


def fit_candidate(points: np.ndarray, label: str, score: float) -> dict | None:
    if len(points) < 20:
        return None
    xy = points[:, :2]
    center = np.median(xy, axis=0)
    centered = xy - center
    cov = np.cov(centered.T) if len(points) > 2 else np.eye(2)
    values, vectors = np.linalg.eigh(cov)
    axis = vectors[:, int(np.argmax(values))]
    yaw = math.atan2(float(axis[1]), float(axis[0])) % (2 * math.pi)
    local = centered @ np.column_stack((axis, np.array([-axis[1], axis[0]])))
    lo, hi = np.percentile(local, [5, 95], axis=0)
    length, width = float(max(hi[0] - lo[0], hi[1] - lo[1])), float(min(hi[0] - lo[0], hi[1] - lo[1]))
    zlo, zhi = np.percentile(points[:, 2], [5, 95])
    if length <= 0.2 or width <= 0.1 or zhi <= zlo:
        return None
    return {"x": float(center[0]), "y": float(center[1]), "z": float((zlo + zhi) / 2),
            "length": min(length + 0.2, 15.0), "width": min(width + 0.2, 4.0),
            "height": min(float(zhi - zlo + 0.2), 4.0), "yaw": yaw,
            "label": label, "score": round(float(score), 4),
            "warn": "2d_lidar_candidate", "fusion_source": "camera+lidar", "npts": int(len(points))}


def is_ego_box(box: dict, radius: float) -> bool:
    """Reject boxes occupying the sensor/car footprint near the origin."""
    half_diag = 0.5 * math.hypot(float(box.get("length", 0)), float(box.get("width", 0)))
    return math.hypot(float(box["x"]), float(box["y"])) <= radius + half_diag


def acceptable_size(box: dict, tolerance: float = 0.35) -> bool:
    """Keep plausible VF dimensions with a small tolerance outside the guideline."""
    names = {str(v): k for k, v in VF_NAMES.items()}
    label_id = names.get(str(box.get("label")), box.get("label"))
    if label_id not in SIZE_RANGE:
        return True
    for value, (lo, hi) in zip((box["length"], box["width"], box["height"]), SIZE_RANGE[label_id]):
        if value < lo * (1 - tolerance) or value > hi * (1 + tolerance):
            return False
    return True


def class_min_points(label: str, args) -> int:
    return {"Car": args.min_points_car, "Cyclist": args.min_points_cyc,
            "Pedestrian": args.min_points_ped}.get(label, args.min_points)


def temporal_match(a: dict, b: dict, max_dist: float = 3.0) -> bool:
    if str(a.get("label")) != str(b.get("label")):
        return False
    distance = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
    return distance <= max_dist and (bev_iou(a, b) >= 0.02 or distance <= max_dist * 0.55)


def stabilize_candidates(frame_boxes: dict[str, list[dict]], frame_names: list[str], keep_isolated: bool) -> int:
    """Suppress isolated low-confidence camera+LiDAR candidates in adjacent frames."""
    removed = 0
    for index, name in enumerate(frame_names):
        neighbors = []
        # Do not compare frames from different sequences.  Lab set B is sparse,
        # so an isolated frame with no same-sequence neighbour must be retained.
        if index and frame_names[index - 1][:3] == name[:3]:
            neighbors.extend(frame_boxes.get(frame_names[index - 1], []))
        if index + 1 < len(frame_names) and frame_names[index + 1][:3] == name[:3]:
            neighbors.extend(frame_boxes.get(frame_names[index + 1], []))
        kept = []
        for box in frame_boxes.get(name, []):
            support = any(temporal_match(box, old) for old in neighbors)
            box["temporal_support"] = int(support) if neighbors else -1
            if (neighbors and box.get("fusion_source") == "camera+lidar"
                    and not support and not keep_isolated):
                removed += 1
                continue
            kept.append(box)
        frame_boxes[name] = kept
    return removed


def load_yolo(model_name: str):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Thiếu ultralytics trong môi trường Python đang chọn.") from exc
    return YOLO(model_name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pred", required=True, help="JSON prediction từ pp_prelabel.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="yolo11n.pt", help="YOLO weights; lần đầu có thể tải từ mạng")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--sequence", type=int, help="chỉ fusion một sequence, ví dụ 1")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--conf-car", type=float, default=None)
    ap.add_argument("--conf-cyclist", type=float, default=None)
    ap.add_argument("--conf-person", type=float, default=None)
    ap.add_argument("--match-iou", type=float, default=0.10)
    ap.add_argument("--add-missed", action="store_true")
    ap.add_argument("--range-m", type=float, default=50.0)
    ap.add_argument("--min-points", type=int, default=0)
    ap.add_argument("--min-points-car", type=int, default=5)
    ap.add_argument("--min-points-cyc", type=int, default=3)
    ap.add_argument("--min-points-ped", type=int, default=2)
    ap.add_argument("--ego-radius", type=float, default=3.0,
                    help="loại box thuộc xe thu dữ liệu quanh LiDAR")
    ap.add_argument("--size-tolerance", type=float, default=0.35)
    ap.add_argument("--keep-isolated", action="store_true",
                    help="giữ candidate camera+LiDAR chỉ xuất hiện một frame")
    ap.add_argument("--plot", help="thư mục ghi ảnh 7 camera + BEV có cuboid fusion")
    args = ap.parse_args(argv)

    prediction = json.loads(Path(args.pred).read_text(encoding="utf-8-sig"))
    frame_names = prediction.get("meta", {}).get("frames", list(prediction.get("frames", {})))
    if args.sequence is not None:
        prefix = f"s{args.sequence:02d}f"
        frame_names = [name for name in frame_names if name.startswith(prefix)]
        if not frame_names:
            raise SystemExit(f"Prediction không có frame của sequence_{args.sequence:02d}.")
    data = Path(args.data)
    rows = vf_d14.frame_rows(data, frame_names)
    model = load_yolo(args.model)
    yolo_device = 0 if args.device == "cuda" else "cpu"
    fused = {}
    stats = {"frames": 0, "boxes": 0, "matched": 0, "added": 0, "removed_ego": 0,
             "removed_size": 0, "removed_points": 0, "removed_temporal": 0}
    for row in rows:
        seq_dir = data / f"sequence_{row['seq']:02d}"
        calib = vf_qa.load_calib(seq_dir)
        points = vf_d14.load_points(row)
        detections = []
        for cam_name, image_path in row["cameras"]:
            result = model.predict(source=str(image_path), device=yolo_device, conf=args.conf, verbose=False)[0]
            if result.boxes is None:
                continue
            for xyxy, conf, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy()):
                name = COCO_TO_VF.get(str(result.names[int(cls)]).lower())
                thresholds = {"Car": args.conf_car, "Cyclist": args.conf_cyclist,
                              "Pedestrian": args.conf_person}
                if name and (thresholds.get(name) is None or float(conf) >= thresholds[name]):
                    detections.append({"cam": cam_name, "bbox": tuple(map(float, xyxy)), "label": name, "conf": float(conf)})
        current = []
        for original in prediction["frames"].get(row["name"], []):
            box = dict(original)
            label = str(box.get("label", ""))
            if math.hypot(float(box["x"]), float(box["y"])) > args.range_m:
                continue
            if is_ego_box(box, args.ego_radius):
                stats["removed_ego"] += 1
                continue
            if not acceptable_size(box, args.size_tolerance):
                stats["removed_size"] += 1
                continue
            if float(box.get("npts", 0)) < class_min_points(label, args):
                stats["removed_points"] += 1
                continue
            current.append(box)
        used = set()
        for box in current:
            best = None
            for idx, det in enumerate(detections):
                if idx in used or not compatible(str(box["label"]), det["label"]):
                    continue
                projected = image_bbox_from_box(box, calib[det["cam"]])
                if projected is None:
                    continue
                score = iou_xyxy(projected, det["bbox"])
                if best is None or score > best[0]:
                    best = (score, idx, det)
            if best and best[0] >= args.match_iou:
                score, idx, det = best
                used.add(idx)
                box["fusion_2d"] = True
                box["fusion_views"] = 1
                box["fusion_iou"] = round(score, 3)
                box["score"] = round(max(float(box.get("score", 0)), 0.5 * float(box.get("score", 0)) + 0.5 * det["conf"]), 4)
                stats["matched"] += 1
            else:
                box["fusion_2d"] = False
        if args.add_missed:
            projected_cache = {}
            for idx, det in enumerate(detections):
                if idx in used:
                    continue
                cam = calib[det["cam"]]
                if det["cam"] not in projected_cache:
                    projected_cache[det["cam"]] = project_points(points, cam)
                uv, valid = projected_cache[det["cam"]]
                x1, y1, x2, y2 = det["bbox"]
                mask = valid & (uv[:, 0] >= x1) & (uv[:, 0] <= x2) & (uv[:, 1] >= y1) & (uv[:, 1] <= y2)
                candidate = fit_candidate(points[mask], det["label"], min(0.49, det["conf"] * 0.5))
                if (candidate and math.hypot(candidate["x"], candidate["y"]) <= args.range_m
                        and not is_ego_box(candidate, args.ego_radius)
                        and acceptable_size(candidate, args.size_tolerance)
                        and candidate["npts"] >= max(20, class_min_points(det["label"], args))
                        and not any(bev_iou(candidate, old) > 0.05 for old in current)):
                    current.append(candidate)
                    stats["added"] += 1
        for idx, box in enumerate(current):
            box["pp_id"] = idx
        fused[row["name"]] = current
        if args.plot:
            from PIL import Image  # noqa: F401 - keeps the optional plotting dependency local
            # vf_qa.render_frame uses the display-only ``idx`` field; prediction
            # JSON uses ``pp_id``.  Do not mutate the saved boxes just for plotting.
            render_boxes = [dict(box, idx=index) for index, box in enumerate(current)]
            sheet, _ = vf_qa.render_frame(row, render_boxes, calib)
            plot_dir = Path(args.plot)
            plot_dir.mkdir(parents=True, exist_ok=True)
            sheet.save(plot_dir / f"{row['name']}.jpg", quality=88)
        stats["frames"] += 1
        stats["boxes"] += len(current)
        print(f"{row['name']}: {len(current)} box, {len(detections)} detections 2D")
    stats["removed_temporal"] = stabilize_candidates(fused, frame_names, args.keep_isolated)
    stats["boxes"] = sum(len(v) for v in fused.values())
    meta = {**prediction.get("meta", {}), "frames": frame_names,
            "fusion_2d": {"model": args.model, "conf": args.conf, "match_iou": args.match_iou,
                          "add_missed": args.add_missed, "range_m": args.range_m,
                          "ego_radius": args.ego_radius,
                          "min_points": {"default": args.min_points, "Car": args.min_points_car,
                                         "Cyclist": args.min_points_cyc, "Pedestrian": args.min_points_ped},
                          "size_tolerance": args.size_tolerance,
                          "temporal_filter": not args.keep_isolated, "stats": stats}}
    output = {"meta": meta, "frames": fused}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Đã ghi {args.out}: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
