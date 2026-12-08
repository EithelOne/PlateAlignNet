from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.demo_components import create_sample_image
from src.inference.factory import create_pipeline
from src.inference.real_backend import (
    STNRectifier,
    ManifestDetector,
    ManualBoxDetector,
    RealPlatePipeline,
    TorchRecognizer,
    load_recognizer,
)
from src.inference.schemas import InferenceOptions, InferenceStatus, RectificationMode
from src.inference.yolo_detector import YoloDetector
from ui.demo_utils import (
    append_history_csv,
    case_gallery,
    history_to_csv,
    read_history_csv,
    response_history_rows,
    sample_video_frames,
)

DEVICE = torch.device("cpu")
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "ccpd_manifest_base" / "samples.jsonl"
CHECKPOINT_DIR = PROJECT_ROOT / "outputs"
DETECTOR_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "detect"
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "end2end_affine_large.pt"
DEFAULT_DETECTOR_WEIGHTS = DETECTOR_OUTPUT_DIR / "yolo_plate" / "weights" / "best.pt"
HISTORY_PATH = PROJECT_ROOT / "outputs" / "demo_history.csv"
CASE_DIR = PROJECT_ROOT / "outputs" / "cases"
PLATE_INPUT_SIZE = (188, 48)


st.set_page_config(page_title="PlateAlignNet Demo", page_icon="🚘", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1320px;}
    [data-testid="stMetric"] {background: #111827; border: 1px solid #26354a; padding: 9px 12px; border-radius: 12px; margin-bottom: 8px;}
    [data-testid="stMetricLabel"] {font-size: 0.78rem;}
    [data-testid="stMetricValue"] {font-size: 1.25rem; line-height: 1.35; overflow-wrap: anywhere;}
    .demo-badge {display:inline-block; padding:5px 10px; border-radius:999px; background:#4b3514; color:#ffd27a; font-size:13px;}
    .real-badge {display:inline-block; padding:5px 10px; border-radius:999px; background:#123c2a; color:#6ff0a8; font-size:13px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_demo_pipeline():
    return create_pipeline("demo")


@st.cache_resource
def get_real_model(checkpoint_path: str):
    """按权重路径缓存模型，避免每次交互都重新加载。"""
    return load_recognizer(checkpoint_path, DEVICE)


@st.cache_resource
def get_yolo_detector(weights_path: str):
    """缓存 YOLO 检测器，避免 Streamlit 重跑时重复加载权重。"""
    return YoloDetector(weights_path, device=str(DEVICE), conf=0.05)


def image_to_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def list_recognizer_checkpoints() -> list[Path]:
    if not CHECKPOINT_DIR.exists():
        return []
    return sorted(
        [
            path
            for path in CHECKPOINT_DIR.glob("end2end_*.pt")
            if "_overfit" not in path.name
        ],
        key=lambda path: path.name,
    )


def list_detector_weights() -> list[Path]:
    if not DETECTOR_OUTPUT_DIR.exists():
        return []
    best_weights = sorted(DETECTOR_OUTPUT_DIR.glob("*/weights/best.pt"))
    if best_weights:
        return best_weights
    return sorted(DETECTOR_OUTPUT_DIR.glob("*/weights/*.pt"))


def preferred_index(paths: list[Path], preferred: Path) -> int:
    try:
        return paths.index(preferred)
    except ValueError:
        return 0


st.title("PlateAlignNet")
st.caption("检测 → STN 几何矫正 → LPRNet 免分割识别")

available_checkpoints = list_recognizer_checkpoints()
available_detector_weights = list_detector_weights()

with st.sidebar:
    st.header("推理设置")
    backend_label = st.radio(
        "后端",
        ["真实模型（YOLOv8 + STN + LPRNet）", "演示启发式后端"],
        index=0 if available_checkpoints else 1,
    )
    use_real = backend_label.startswith("真实模型")

    checkpoint_path: Path | None = None
    detector_weights_path: Path | None = None
    box_source = "YOLOv8 自动检测"
    manifest_path: Path | None = None
    manual_box: tuple[int, int, int, int] | None = None
    mode_label = "（由权重决定）"
    confidence = 0.25
    max_detections = 3

    if use_real:
        if not available_checkpoints:
            st.error("outputs/ 下没有可用的端到端识别权重。")
        else:
            chosen = st.selectbox(
                "识别权重（STN + LPRNet）",
                [path.name for path in available_checkpoints],
                index=preferred_index(available_checkpoints, DEFAULT_CHECKPOINT),
            )
            checkpoint_path = CHECKPOINT_DIR / chosen

        box_source = st.radio(
            "车牌框来源",
            ["YOLOv8 自动检测", "数据集真值框（调试）", "手工指定矩形框（调试）"],
            index=0 if available_detector_weights else 1,
            help="默认使用已训练的 YOLOv8。真值框和手工框用于排查检测或识别问题。",
        )
        if box_source == "YOLOv8 自动检测":
            if not available_detector_weights:
                st.error("outputs/detect/ 下没有可用的 YOLO 检测权重。")
            else:
                detector_labels = [str(path.relative_to(PROJECT_ROOT)) for path in available_detector_weights]
                detector_choice = st.selectbox(
                    "YOLOv8 检测权重",
                    detector_labels,
                    index=preferred_index(available_detector_weights, DEFAULT_DETECTOR_WEIGHTS),
                )
                detector_weights_path = PROJECT_ROOT / detector_choice
            confidence = st.slider("检测置信度", 0.05, 0.90, 0.25, 0.05)
            max_detections = st.slider("最多处理车牌数", 1, 5, 3)
        elif box_source == "数据集真值框（调试）":
            manifest_input = st.text_input("数据清单路径", value=str(DEFAULT_MANIFEST))
            manifest_path = Path(manifest_input)
            if not manifest_path.exists():
                st.warning("清单文件不存在，请先运行 ccpd_parser 生成。")
    else:
        mode_label = st.selectbox("STN 模式", ["仿射（占位）", "透视（占位）", "关闭"])
        confidence = st.slider("检测置信度", 0.05, 0.90, 0.25, 0.05)

mode_map = {
    "仿射（占位）": RectificationMode.AFFINE,
    "透视（占位）": RectificationMode.PERSPECTIVE,
    "关闭": RectificationMode.OFF,
}

real_info = None
real_model = None
if use_real and checkpoint_path is not None:
    try:
        real_model, real_info = get_real_model(str(checkpoint_path))
        st.markdown(
            f'<span class="real-badge">真实模型：{real_info.mode} · 参数 {real_info.total_parameters:,}</span>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"STN {real_info.stn_parameters:,} + LPRNet {real_info.lprnet_parameters:,} 参数"
            f" · 权重 {Path(real_info.checkpoint).name}"
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"权重加载失败：{exc}")
        st.stop()
else:
    st.markdown(
        '<span class="demo-badge">当前为启发式演示后端，不代表模型精度</span>',
        unsafe_allow_html=True,
    )

def build_pipeline(detector: object, model: object, backend_name: str) -> RealPlatePipeline:
    return RealPlatePipeline(
        detector=detector,  # type: ignore[arg-type]
        rectifier=STNRectifier(model, DEVICE),  # type: ignore[arg-type]
        recognizer=TorchRecognizer(model, DEVICE),  # type: ignore[arg-type]
        backend_name=backend_name,
    )


def current_real_pipeline(manual_box_value: tuple[int, int, int, int] | None = None):
    if real_model is None:
        raise RuntimeError("真实识别模型未加载")
    if box_source == "YOLOv8 自动检测":
        if detector_weights_path is None:
            raise FileNotFoundError("未找到 YOLOv8 检测权重")
        detector = get_yolo_detector(str(detector_weights_path))
        return build_pipeline(detector, real_model, "real-model/yolov8")
    if box_source.startswith("手工指定"):
        detector = ManualBoxDetector()
        detector.set_box(manual_box_value)
        return build_pipeline(detector, real_model, "real-model/manual-box")
    return build_pipeline(
        ManifestDetector(manifest_path), real_model, "real-model/ground-truth-box"
    )


def inference_options() -> InferenceOptions:
    return InferenceOptions(
        rectification=RectificationMode.AFFINE if use_real else mode_map[mode_label],
        confidence_threshold=confidence,
        plate_size=PLATE_INPUT_SIZE,
        max_detections=max_detections,
    )


def run_current_pipeline(
    image: Image.Image,
    *,
    image_name: str | None = None,
    manual_box_value: tuple[int, int, int, int] | None = None,
):
    if use_real:
        pipeline = current_real_pipeline(manual_box_value)
        return pipeline.run(image, inference_options(), image_name=image_name)
    return get_demo_pipeline().run(image, inference_options())


def record_response(response, *, source: str, input_type: str) -> None:
    append_history_csv(
        HISTORY_PATH,
        response_history_rows(response, source=source, input_type=input_type),
    )


def show_response(response, source_image: Image.Image, *, compact: bool = False) -> None:
    if response.status == InferenceStatus.ERROR:
        st.error(response.message)
        return
    if response.status == InferenceStatus.NO_PLATE:
        st.warning(response.message)
        return
    if compact:
        st.image(response.annotated_image or source_image, width="stretch")
        texts = " / ".join(plate.recognition.text or "（空）" for plate in response.plates)
        st.caption(f"{texts} · {response.timing_ms.get('total', 0.0):.1f} ms")
        return

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        st.subheader("检测结果")
        st.image(response.annotated_image or source_image, width="stretch")
        st.caption(f"后端：{response.backend} · 阈值 {confidence:.2f}")
    with right:
        st.subheader("阶段结果")
        st.metric("总耗时", f"{response.timing_ms.get('total', 0.0):.1f} ms")
        for index, plate in enumerate(response.plates, start=1):
            with st.container(border=True):
                if len(response.plates) > 1:
                    st.markdown(f"**候选车牌 {index}**")
                st.metric("车牌文本", plate.recognition.text or "（空）")
                det_metric, rec_metric = st.columns(2)
                det_metric.metric("检测置信度", f"{plate.detection.confidence:.0%}")
                rec_metric.metric("识别置信度", f"{plate.recognition.confidence:.0%}")
                before, after = st.columns(2)
                before.image(plate.raw_plate, caption="原始车牌 ROI", width="stretch")
                mode_text = real_info.mode if real_info else mode_label
                after.image(
                    plate.rectified_plate,
                    caption=f"矫正输出 · {mode_text}",
                    width="stretch",
                )
                st.caption(
                    f"检测 {response.timing_ms.get('detect', 0.0):.2f} ms · "
                    f"矫正 {plate.timing_ms.get('rectify', 0.0):.2f} ms · "
                    f"识别 {plate.timing_ms.get('recognize', 0.0):.2f} ms"
                )

    if response.annotated_image is not None:
        download_image, download_json = st.columns(2)
        download_image.download_button(
            "下载可视化结果",
            data=image_to_png(response.annotated_image),
            file_name="platealignnet_result.png",
            mime="image/png",
            width="stretch",
        )
        download_json.download_button(
            "下载结构化结果",
            data=json.dumps(response.to_dict(), ensure_ascii=False, indent=2),
            file_name="platealignnet_result.json",
            mime="application/json",
            width="stretch",
        )


single_tab, batch_tab, video_tab, compare_tab, history_tab, architecture_tab = st.tabs(
    ["单图 / 摄像头", "批量图片", "视频", "STN 对比", "历史与案例", "接口说明"]
)

with single_tab:
    input_mode = st.radio(
        "输入方式", ["上传图片", "摄像头拍照", "内置样例"], horizontal=True
    )
    uploaded = None
    if input_mode == "上传图片":
        uploaded = st.file_uploader(
            "上传车辆图片", type=["jpg", "jpeg", "png", "webp"], key="single_upload"
        )
    elif input_mode == "摄像头拍照":
        uploaded = st.camera_input("拍摄车牌图片")
        st.caption("此入口用于单帧拍照识别；实时连续摄像头流不作为本轮验收承诺。")

    source_image = None
    image_name = None
    try:
        if uploaded is not None:
            source_image = Image.open(uploaded).convert("RGB")
            image_name = getattr(uploaded, "name", "camera.jpg")
        elif input_mode == "内置样例":
            source_image = create_sample_image()
            image_name = "built-in-sample.png"
    except Exception as exc:  # noqa: BLE001
        st.error(f"无法读取图片：{exc}")

    manual_box = None
    if source_image is not None and use_real and box_source.startswith("手工指定"):
        width, height = source_image.size
        st.markdown("**手工框选车牌区域**")
        col_a, col_b, col_c, col_d = st.columns(4)
        x1 = col_a.number_input("x1", 0, width, int(width * 0.35), step=1)
        y1 = col_b.number_input("y1", 0, height, int(height * 0.60), step=1)
        x2 = col_c.number_input("x2", 0, width, int(width * 0.65), step=1)
        y2 = col_d.number_input("y2", 0, height, int(height * 0.80), step=1)
        manual_box = (int(x1), int(y1), int(x2), int(y2))

    if source_image is None:
        st.info("选择一种输入方式后开始识别。")
    elif st.button("开始识别", type="primary", key="run_single"):
        try:
            response = run_current_pipeline(
                source_image, image_name=image_name, manual_box_value=manual_box
            )
            record_response(response, source=image_name or "image", input_type="single")
            st.session_state["single_result"] = (image_name, source_image, response)
        except Exception as exc:  # noqa: BLE001
            st.error(f"识别失败：{exc}")

    stored_single = st.session_state.get("single_result")
    if stored_single and stored_single[0] == image_name:
        show_response(stored_single[2], stored_single[1])

with batch_tab:
    batch_files = st.file_uploader(
        "上传多张图片",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_upload",
    )
    st.caption("真实模型模式使用 YOLO 自动检测；每张图片的结果都会自动记入历史。")
    if batch_files and st.button("运行批量识别", type="primary"):
        if use_real and box_source != "YOLOv8 自动检测":
            st.error("批量识别请将侧边栏的车牌框来源设为 YOLOv8 自动检测。")
        else:
            progress = st.progress(0.0, text="准备批量识别")
            results = []
            for index, item in enumerate(batch_files, start=1):
                try:
                    image = Image.open(item).convert("RGB")
                    response = run_current_pipeline(image, image_name=item.name)
                    record_response(response, source=item.name, input_type="batch")
                    results.append((item.name, image, response))
                except Exception as exc:  # noqa: BLE001
                    st.error(f"{item.name}: {exc}")
                progress.progress(index / len(batch_files), text=f"处理 {item.name}")
            st.session_state["batch_results"] = results
            progress.empty()
    for name, image, response in st.session_state.get("batch_results", []):
        with st.expander(name, expanded=response.status != InferenceStatus.OK):
            show_response(response, image, compact=True)

with video_tab:
    video_file = st.file_uploader(
        "上传视频", type=["mp4", "mov", "avi", "mkv"], key="video_upload"
    )
    interval_col, limit_col = st.columns(2)
    every_n = interval_col.number_input("每 N 帧处理一帧", 1, 120, 10)
    frame_limit = limit_col.number_input("最多处理帧数", 1, 300, 60)
    st.caption("设为 N=1 即逐帧处理；间隔抽帧可用于快速演示长视频。")
    if video_file is not None:
        st.video(video_file)
    if video_file is not None and st.button("开始视频识别", type="primary"):
        if use_real and box_source != "YOLOv8 自动检测":
            st.error("视频识别请使用 YOLOv8 自动检测。")
        else:
            try:
                frames = sample_video_frames(
                    video_file.getvalue(),
                    suffix=Path(video_file.name).suffix,
                    every_n=int(every_n),
                    max_frames=int(frame_limit),
                )
                if not frames:
                    st.session_state.pop("video_results", None)
                    st.warning("视频中没有可解码的画面，请检查文件格式或编码。")
                else:
                    progress = st.progress(0.0, text="解析视频完成")
                    results = []
                    for index, frame in enumerate(frames, start=1):
                        source = f"{video_file.name}#frame={frame.index}"
                        response = run_current_pipeline(frame.image, image_name=source)
                        record_response(response, source=source, input_type="video")
                        results.append((frame, response))
                        progress.progress(index / len(frames), text=f"处理帧 {frame.index}")
                    st.session_state["video_results"] = results
                    progress.empty()
            except Exception as exc:  # noqa: BLE001
                st.error(f"视频处理失败：{exc}")
    video_results = st.session_state.get("video_results", [])
    if video_results:
        st.success(f"已处理 {len(video_results)} 帧。")
        for frame, response in video_results[:12]:
            with st.expander(f"帧 {frame.index} · {frame.timestamp_s:.2f}s"):
                show_response(response, frame.image, compact=True)
        if len(video_results) > 12:
            st.caption("页面仅展示前 12 帧，全部结果已写入历史 CSV。")

with compare_tab:
    compare_file = st.file_uploader(
        "上传对比图片", type=["jpg", "jpeg", "png", "webp"], key="compare_upload"
    )
    mode_defaults = [
        name
        for name in ["end2end_off.pt", "end2end_affine.pt", "end2end_perspective.pt"]
        if (CHECKPOINT_DIR / name).exists()
    ]
    compare_names = st.multiselect(
        "选择 2–3 个模式权重",
        [path.name for path in available_checkpoints],
        default=mode_defaults,
        max_selections=3,
    )
    if compare_file is not None and st.button("运行并排对比", type="primary"):
        if len(compare_names) < 2:
            st.error("请至少选择两个权重。")
        elif detector_weights_path is None:
            st.error("并排对比需要 YOLOv8 检测权重。")
        else:
            try:
                image = Image.open(compare_file).convert("RGB")
                detector = get_yolo_detector(str(detector_weights_path))
                results = []
                for name in compare_names:
                    model, info = get_real_model(str(CHECKPOINT_DIR / name))
                    pipeline = build_pipeline(detector, model, f"compare/{info.mode}")
                    response = pipeline.run(
                        image, inference_options(), image_name=compare_file.name
                    )
                    record_response(
                        response,
                        source=compare_file.name,
                        input_type=f"compare-{info.mode}",
                    )
                    results.append((name, info.mode, image, response))
                st.session_state["compare_results"] = results
            except Exception as exc:  # noqa: BLE001
                st.error(f"对比失败：{exc}")
    comparison = st.session_state.get("compare_results", [])
    if comparison:
        columns = st.columns(len(comparison))
        for column, (name, mode, image, response) in zip(columns, comparison):
            with column:
                st.markdown(f"**{mode}**")
                st.caption(name)
                show_response(response, image, compact=True)

with history_tab:
    st.subheader("识别历史")
    history_rows = read_history_csv(HISTORY_PATH)
    if history_rows:
        st.dataframe(history_rows, width="stretch", hide_index=True)
        st.download_button(
            "导出历史 CSV",
            data=history_to_csv(history_rows),
            file_name="platealignnet_history.csv",
            mime="text/csv",
        )
    else:
        st.info("尚无历史记录，完成一次识别后会自动保存。")

    st.subheader("错误与成功案例画廊")
    cases = case_gallery(CASE_DIR)
    if not cases:
        st.info("outputs/cases/ 下尚无案例图。")
    for case in cases:
        with st.expander(str(case["name"]), expanded=str(case["name"]).startswith("failure")):
            stages = [
                ("原图", "original"),
                ("检测", "detected"),
                ("矫正", "rectified"),
                ("结果", "result"),
            ]
            columns = st.columns(4)
            for column, (caption, key) in zip(columns, stages):
                if key in case:
                    column.image(str(case[key]), caption=caption, width="stretch")

with architecture_tab:
    st.subheader("真实模型是怎么接进来的")
    st.code(
        """Detector.detect(image, confidence_threshold) -> list[Detection]
    YOLOv8 模式：对任意上传图片自动输出检测框与置信度
    真值框模式：按上传文件名在 samples.jsonl 里查出 bbox
    手工模式：界面输入框给出的矩形

Rectifier.rectify(plate_image, mode, output_size) -> image
    裁剪图 -> 188x48 -> 模型内的 STN -> 94x24 矫正图

Recognizer.recognize(plate_image) -> Recognition
    94x24 -> 模型内的 LPRNet -> CTC 解码 -> 文本 + 置信度

PlatePipeline.run(image, options) -> InferenceResponse""",
        language="python",
    )
    if real_info is not None:
        st.markdown("**当前权重自描述信息**")
        st.json(real_info.as_dict())
    st.markdown(
        "训练好的三种几何模式分别保存在 `outputs/end2end_off.pt`、`end2end_affine.pt`、"
        "`end2end_perspective.pt`，在左侧下拉切换即可对比。**几何模式由权重决定**，"
        "界面不会再改动模型内部的 STN。"
    )
