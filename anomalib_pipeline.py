# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Complete Pipeline Example for Anomalib.

This example demonstrates a complete workflow including:
1. Training a model
2. Exporting for deployment
3. Running inference
"""

import cv2
import torch
import numpy as np
from pathlib import Path

from anomalib.data import MVTecAD, PredictDataset


from anomalib.deploy import ExportType
from anomalib.engine import Engine
from anomalib.models import Patchcore

# 1. Training Phase
# ----------------
print("Starting Training Phase...")

# Initialize components
model = Patchcore()
datamodule = MVTecAD(
    root=Path("./datasets/MVTecAD"),
    category="bottle",
    train_batch_size=32,
)

# Configure training engine
engine = Engine(
    max_epochs=1,
    enable_checkpointing=True,
    default_root_dir="results",
)

# Train the model
engine.fit(model=model, datamodule=datamodule)


# 2. Inference Phase
# ----------------
print("\nStarting Inference Phase...")

# Prepare test data
test_data = PredictDataset(
    path=Path("./datasets/MVTecAD/bottle/test"),
    image_size=(256, 256),
)

# Run inference on Lightning model.
predictions = engine.predict(
    model=model,
    dataset=test_data,
)

# Process results
if False:
    print("\nProcessing Results...")
    def norm_path(p):
        # p가 ['.../img.png'] 같은 리스트/튜플이면 첫 원소를 사용
        if isinstance(p, (list, tuple)) and len(p) > 0:
            p = p[0]
        # 텐서/넘파이일 수도 있으므로 문자열로 변환
        if isinstance(p, (np.ndarray, torch.Tensor)):
            p = p.reshape(-1)[0]
            p = p.item() if hasattr(p, "item") else str(p)
        # Path로 통일
        return Path(str(p))

    def get_field(obj, name, default=None):
        # dict 형태일 때
        if isinstance(obj, dict):
            return obj.get(name, default)
        # 네임스페이스/데이터클래스/커스텀 객체일 때
        return getattr(obj, name, default)

    def to_scalar(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().view(-1)[0].item()
        if isinstance(x, np.ndarray):
            return float(x.reshape(-1)[0])
        if x is None:
            return None
        return float(x)

    def as_numpy(x):
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def overlay_heatmap_on_image(img_bgr, heatmap, alpha=0.5):
        hm = heatmap.astype(np.float32)
        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-12)
        hm_u8 = (hm * 255).astype(np.uint8)
        hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
        if hm_color.shape[:2] != img_bgr.shape[:2]:
            hm_color = cv2.resize(hm_color, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(img_bgr, 1 - alpha, hm_color, alpha, 0)

    def draw_mask_contours(img_bgr, mask_bin):
        contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        vis = img_bgr.copy()
        cv2.drawContours(vis, contours, -1, (0,255,0), 2)
        return vis

    save_dir = Path("viz_out"); save_dir.mkdir(parents=True, exist_ok=True)

    print("\nProcessing Results...")
    if predictions is not None:
        for prediction in predictions:
            # 공통 키 후보들을 객체/딕셔너리 모두에서 안전하게 가져오기
            image_path  = get_field(prediction, "image_path")
            image_path = norm_path(image_path)
            pred_score  = get_field(prediction, "pred_score",  get_field(prediction, "anomaly_score"))
            pred_label  = get_field(prediction, "pred_label",  get_field(prediction, "label"))
            anomaly_map = get_field(prediction, "anomaly_map")
            pred_mask   = get_field(prediction, "pred_mask",   get_field(prediction, "mask"))

            # 스칼라/배열 변환
            score_val = to_scalar(pred_score) if pred_score is not None else None
            label_val = to_scalar(pred_label) if pred_label is not None else None

            print(f"Image: {image_path}")
            if score_val is not None:
                print(f"Anomaly Score: {score_val:.3f}")
            if label_val is not None:
                print(f"Is Anomalous: {bool(int(label_val))}")

            # 시각화 (anomaly_map 우선, 없으면 pred_mask를 임계 처리)
            if image_path is None:
                continue
            img_bgr = cv2.imread(str(image_path))
            if img_bgr is None:
                continue

            amap = as_numpy(anomaly_map)
            pmask = as_numpy(pred_mask)

            # heatmap overlay
            if amap is not None:
                if amap.ndim == 3:
                    amap = np.squeeze(amap)
                blended = overlay_heatmap_on_image(img_bgr, amap, alpha=0.5)
                out_hm = save_dir / (Path(image_path).stem + "_heatmap.jpg")
                cv2.imwrite(str(out_hm), blended)
                print(f"Saved heatmap overlay → {out_hm}")

            # contour (mask가 없으면 anomaly_map 상위 분위수로 이진화)
            mask_bin = None
            if pmask is not None:
                if pmask.ndim == 3:
                    pmask = np.squeeze(pmask)
                mask_bin = (pmask > 0.5).astype(np.uint8) * 255
            elif amap is not None:
                thr = np.quantile(amap, 0.98)  # 검증셋으로 튜닝 권장
                mask_bin = (amap >= thr).astype(np.uint8) * 255

            if mask_bin is not None:
                if mask_bin.shape != img_bgr.shape[:2]:
                    mask_bin = cv2.resize(mask_bin, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                vis_cnt = draw_mask_contours(img_bgr, mask_bin)
                out_cnt = save_dir / (Path(image_path).stem + "_contour.jpg")
                cv2.imwrite(str(out_cnt), vis_cnt)
                print(f"Saved mask contours → {out_cnt}")

# 3. Export Phase
# --------------
print("\nStarting Export Phase...")

# Export to OPENVINO format
engine.export(
    model=model,
    export_root=Path("exported_models"),
    input_size=(256, 256),  # Adjust based on your needs
    export_type=ExportType.OPENVINO,  # or OPENVINO
)

# Exported model can be used for inference to accelerate the inference speed.
