from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import cv2
import numpy as np
import tempfile
import os
import shutil
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from typing import List, Dict, Any, Optional
import uvicorn
import base64
from pydantic import BaseModel, validator
import time
import io

# 创建FastAPI应用
app = FastAPI(
    title="卡通人物识别API",
    description="基于YOLOv8的卡通人物检测和识别服务",
    version="1.0.0"
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 创建static文件夹（如果不存在）
static_dir = "static"
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

# 挂载静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")

# 主页路由
@app.get("/", response_class=HTMLResponse)
async def get_home():
    """返回主页面"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>动漫人物识别</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
    </head>
    <body>
        <h1>动漫人物识别系统</h1>
        <p>请访问 <a href="/static/index.html">/static/index.html</a> 查看完整界面</p>
    </body>
    </html>
    """

# 模型路径
DETECT_MODEL_PATH = "runs/train/icartoon_detect2/weights/best.pt"
RECOG_MODEL_PATH = "runs/train/icartoon_recog/weights/best.pt"

# 全局变量存储模型
detect_model = None
recog_model = None

# 响应数据模型
class DetectionResult(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    box: Dict[str, List[float]]  # YOLO Boxes 各种格式的坐标
    """
    box 包含:
    {
        'xywh': [x_center, y_center, width, height],
        'xywhn': [x_center_norm, y_center_norm, width_norm, height_norm],
        'xyxy': [x1, y1, x2, y2],
        'xyxyn': [x1_norm, y1_norm, x2_norm, y2_norm]
    }
    """

class RecognitionResult(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    box: Dict[str, List[float]]  # YOLO Boxes 各种格式的坐标

class InferenceStats(BaseModel):
    preprocess_time: Optional[float] = None
    inference_time: Optional[float] = None
    postprocess_time: Optional[float] = None
    total_time: float
    image_shape: List[int]  # [height, width, channels]
    input_shape: Optional[List[int]] = None  # [batch, channels, height, width]

class CombinedResult(BaseModel):
    detection: DetectionResult
    recognition: Optional[RecognitionResult] = None

class APIResponse(BaseModel):
    success: bool
    message: str
    results: List[CombinedResult]
    processing_time: float
    inference_stats: Optional[InferenceStats] = None
    image_with_boxes: Optional[str] = None  # base64编码的图像

# 初始化模型
@app.on_event("startup")
async def load_models():
    global detect_model, recog_model
    try:
        if os.path.exists(DETECT_MODEL_PATH):
            detect_model = YOLO(DETECT_MODEL_PATH)
            print(f"检测模型加载成功: {DETECT_MODEL_PATH}")
        else:
            print(f"警告: 检测模型文件不存在: {DETECT_MODEL_PATH}")
            
        if os.path.exists(RECOG_MODEL_PATH):
            recog_model = YOLO(RECOG_MODEL_PATH, task="detect")  # 识别模型实际上是检测模型
            print(f"识别模型加载成功: {RECOG_MODEL_PATH}")
        else:
            print(f"警告: 识别模型文件不存在: {RECOG_MODEL_PATH}")
    except Exception as e:
        print(f"模型加载失败: {str(e)}")

# 辅助函数：将YOLO Boxes对象转换为字典格式
def convert_yolo_box_to_dict(box) -> Dict[str, List[float]]:
    """
    将YOLO Boxes对象转换为包含各种格式坐标的字典
    
    Args:
        box: YOLO Boxes对象
        
    Returns:
        包含xywh, xywhn, xyxy, xyxyn格式的字典
    """
    return {
        'xywh': box.xywh[0].cpu().numpy().tolist(),
        'xywhn': box.xywhn[0].cpu().numpy().tolist(),
        'xyxy': box.xyxy[0].cpu().numpy().tolist(),
        'xyxyn': box.xyxyn[0].cpu().numpy().tolist()
    }

def convert_roi_box_to_original_coords(roi_box, expanded_bbox, original_image_shape):
    """
    将ROI区域内的检测框坐标转换为原始图片的坐标系统
    
    Args:
        roi_box: ROI区域内的YOLO box对象
        expanded_bbox: ROI区域在原图中的坐标 [x1_exp, y1_exp, x2_exp, y2_exp]
        original_image_shape: 原始图片形状 (height, width, channels)
        
    Returns:
        包含转换后坐标的字典
    """
    # 获取ROI区域的坐标和尺寸
    x1_exp, y1_exp, x2_exp, y2_exp = expanded_bbox
    roi_width = x2_exp - x1_exp
    roi_height = y2_exp - y1_exp
    
    # 获取原始图片尺寸
    orig_height, orig_width = original_image_shape[:2]
    
    # 获取ROI内的相对坐标
    roi_xyxy = roi_box.xyxy[0].cpu().numpy().tolist()  # [x1, y1, x2, y2] 相对于ROI
    roi_x1, roi_y1, roi_x2, roi_y2 = roi_xyxy
    
    # 转换为原图绝对坐标
    orig_x1 = x1_exp + roi_x1
    orig_y1 = y1_exp + roi_y1
    orig_x2 = x1_exp + roi_x2
    orig_y2 = y1_exp + roi_y2
    
    # 确保坐标在有效范围内
    orig_x1 = max(0, min(orig_width, orig_x1))
    orig_y1 = max(0, min(orig_height, orig_y1))
    orig_x2 = max(0, min(orig_width, orig_x2))
    orig_y2 = max(0, min(orig_height, orig_y2))
    
    # 计算中心点和宽高
    width = orig_x2 - orig_x1
    height = orig_y2 - orig_y1
    center_x = orig_x1 + width / 2
    center_y = orig_y1 + height / 2
    
    # 计算归一化坐标
    center_x_norm = center_x / orig_width
    center_y_norm = center_y / orig_height
    width_norm = width / orig_width
    height_norm = height / orig_height
    x1_norm = orig_x1 / orig_width
    y1_norm = orig_y1 / orig_height
    x2_norm = orig_x2 / orig_width
    y2_norm = orig_y2 / orig_height
    
    return {
        'xywh': [center_x, center_y, width, height],
        'xywhn': [center_x_norm, center_y_norm, width_norm, height_norm],
        'xyxy': [orig_x1, orig_y1, orig_x2, orig_y2],
        'xyxyn': [x1_norm, y1_norm, x2_norm, y2_norm]
    }

# 辅助函数：图像预处理
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """将上传的图像转换为OpenCV格式"""
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="无法解析图像文件")
    return image

# 辅助函数：智能提取检测区域
def extract_detection_region_advanced(image: np.ndarray, bbox: List[float], margin_ratio: float = 0.3) -> tuple:
    """
    2. 区域裁剪：高质量ROI提取
    从原图中智能提取检测到的区域，适当扩大裁剪区域包含更多上下文
    
    Args:
        image: 原始图像
        bbox: 边界框 [x1, y1, x2, y2]
        margin_ratio: 边距比例，基于检测框大小计算
    
    Returns:
        (roi_image, expanded_bbox, original_bbox)
    """
    x1, y1, x2, y2 = map(int, bbox)
    h, w = image.shape[:2]
    
    # 计算检测框的宽高
    box_w = x2 - x1
    box_h = y2 - y1
    
    # 根据检测框大小动态计算边距
    # 对于小的检测框，需要更大的边距比例来获取足够的上下文
    min_size = min(box_w, box_h)
    if min_size < 50:
        margin_ratio = 0.5  # 小目标需要更多上下文
    elif min_size < 100:
        margin_ratio = 0.4
    else:
        margin_ratio = 0.3  # 大目标使用标准边距
    
    # 计算扩展边距
    margin_x = int(box_w * margin_ratio)
    margin_y = int(box_h * margin_ratio)
    
    # 应用边距并确保坐标在图像范围内
    x1_exp = max(0, x1 - margin_x)
    y1_exp = max(0, y1 - margin_y)
    x2_exp = min(w, x2 + margin_x)
    y2_exp = min(h, y2 + margin_y)
    
    # 确保扩展后的区域有效
    if x2_exp <= x1_exp or y2_exp <= y1_exp:
        # 如果扩展失败，使用原始区域
        x1_exp, y1_exp, x2_exp, y2_exp = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    
    roi = image[y1_exp:y2_exp, x1_exp:x2_exp]
    expanded_bbox = [x1_exp, y1_exp, x2_exp, y2_exp]
    original_bbox = [x1, y1, x2, y2]
    
    return roi, expanded_bbox, original_bbox

# 辅助函数：提取推理统计信息
def extract_inference_stats(results, image_shape: tuple, total_time: float) -> InferenceStats:
    """提取YOLO推理的详细统计信息"""
    stats = InferenceStats(
        total_time=total_time,
        image_shape=list(image_shape)
    )
    
    if results and len(results) > 0:
        result = results[0]
        # 提取速度信息
        if hasattr(result, 'speed') and result.speed:
            speed = result.speed
            stats.preprocess_time = speed.get('preprocess', 0)
            stats.inference_time = speed.get('inference', 0) 
            stats.postprocess_time = speed.get('postprocess', 0)
        
        # 提取输入形状信息
        if hasattr(result, 'orig_shape'):
            stats.image_shape = list(result.orig_shape)
        
        # 如果有模型输入形状信息
        if hasattr(result, 'names'):
            # 从结果中推断输入形状
            if hasattr(result, 'boxes') and result.boxes is not None:
                # 通常YOLO输入是 (batch, 3, height, width)
                stats.input_shape = [1, 3, 640, 640]  # 默认值，可能需要根据实际模型调整
    
    return stats
# API端点：获取yolo recognition所有角色列表
@app.get("/characters", response_model=Dict[str, Any])
async def get_characters():
    if recog_model is None:
        raise HTTPException(status_code=500, detail="识别模型未加载")

    try:
        # 获取所有角色名称
        characters = recog_model.names
        return {"success": True, "characters": characters}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取角色列表失败: {str(e)}")

# API端点：仅检测
@app.post("/detect", response_model=APIResponse)
async def detect_objects(file: UploadFile = File(...)):
    """对上传的图像进行目标检测"""
    if detect_model is None:
        raise HTTPException(status_code=500, detail="检测模型未加载")
    
    start_time = time.time()
    
    try:
        # 读取和预处理图像
        image_bytes = await file.read()
        image = preprocess_image(image_bytes)
        
        # 执行检测
        detect_start = time.time()
        results = detect_model(image, verbose=True)
        detect_time = time.time() - detect_start
        
        # 提取推理统计信息
        inference_stats = extract_inference_stats(results, image.shape, detect_time)
        
        # 解析检测结果
        detections = []
        total_detections = 0
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                total_detections += len(boxes)
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    class_name = detect_model.names[cls]
                    
                    detection = DetectionResult(
                        class_id=cls,
                        class_name=class_name,
                        confidence=float(conf),
                        box=convert_yolo_box_to_dict(box)
                        )
                    
                    combined = CombinedResult(detection=detection)
                    detections.append(combined)
        
        processing_time = time.time() - start_time
        
        # 打印详细检测信息
        print(f"检测完成:")
        print(f"  - 图像尺寸: {image.shape[1]}x{image.shape[0]}")
        print(f"  - 检测到目标数量: {total_detections}")
        print(f"  - 预处理时间: {inference_stats.preprocess_time:.1f}ms")
        print(f"  - 推理时间: {inference_stats.inference_time:.1f}ms") 
        print(f"  - 后处理时间: {inference_stats.postprocess_time:.1f}ms")
        print(f"  - 总处理时间: {processing_time*1000:.1f}ms")
        
        return APIResponse(
            success=True,
            message=f"检测完成，发现 {len(detections)} 个目标",
            results=detections,
            processing_time=processing_time,
            inference_stats=inference_stats
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检测失败: {str(e)}")

# API端点：仅识别
@app.post("/recognize", response_model=APIResponse)
async def recognize_only(file: UploadFile = File(...)):
    """对上传的图像进行识别（不进行检测）"""
    if recog_model is None:
        raise HTTPException(status_code=500, detail="识别模型未加载")
    
    start_time = time.time()
    
    try:
        # 读取和预处理图像
        image_bytes = await file.read()
        image = preprocess_image(image_bytes)
        
        # 直接对整个图像进行识别（使用检测模型）
        recog_results = recog_model.predict(
            source=image,
            imgsz=640,
            conf=0.1,
            iou=0.5,
            verbose=False
        )
        
        combined_results = []
        if recog_results and len(recog_results) > 0:
            recog_r = recog_results[0]
            if recog_r.boxes and len(recog_r.boxes) > 0:
                # 找到置信度最高的检测框
                best_box = None
                best_conf = 0
                best_cls = 0
                
                for box in recog_r.boxes:
                    conf = float(box.conf[0])
                    if conf > best_conf:
                        best_conf = conf
                        best_cls = int(box.cls[0])
                        best_box = box
                
                if best_box is not None:
                    recog_class_name = recog_model.names[best_cls]
                    
                    # 获取实际的检测框坐标
                    x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy()
                    
                    recognition = RecognitionResult(
                        class_id=best_cls,
                        class_name=recog_class_name,
                        confidence=float(best_conf),
                        box=convert_yolo_box_to_dict(best_box)
                    )
                    
                    # 创建对应的检测结果
                    detection = DetectionResult(
                        class_id=best_cls,
                        class_name=recog_class_name,
                        confidence=float(best_conf),
                        box=convert_yolo_box_to_dict(best_box)
                    )
                    
                    combined = CombinedResult(
                        detection=detection,
                        recognition=recognition
                    )
                    combined_results.append(combined)
        
        processing_time = time.time() - start_time
        
        return APIResponse(
            success=True,
            message=f"识别完成，识别结果: {combined_results[0].recognition.class_name if combined_results else '无'}",
            results=combined_results,
            processing_time=processing_time
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"识别失败: {str(e)}")

# API端点：更好识别
@app.post("/better_recognize", response_model=APIResponse)
async def better_recognize():
    pass


# API端点：检测+识别
@app.post("/detect_recognize", response_model=APIResponse)
async def detect_and_recognize(
    file: UploadFile = File(...),
    detect_conf: float = Form(0.1),  # 1. 人脸检测：高召回率模式，使用低置信度阈值
    recog_conf: float = Form(0.1),   # 保持识别阈值
    iou_threshold: float = Form(0.5), # IoU阈值用于NMS
    max_det: int = Form(100)         # 最大检测数量
):
    """
    对上传的图像进行检测和识别，采用优化的四阶段流程：
    1. 人脸检测 - 高召回率模式，使用低置信度阈值确保不漏检
    2. 区域裁剪 - 高质量ROI提取，适当扩大裁剪区域
    3. 人物识别 - 优化推理配置，调整尺寸、批量处理等参数  
    4. 后处理 - 多维度过滤，利用置信度、相似度等综合判断
    """
    if detect_model is None:
        raise HTTPException(status_code=500, detail="检测模型未加载")
    if recog_model is None:
        raise HTTPException(status_code=500, detail="识别模型未加载")
    
    start_time = time.time()
    
    try:
        # 读取和预处理图像
        image_bytes = await file.read()
        image = preprocess_image(image_bytes)
        
        # 1. 人脸检测：高召回率模式 - 使用低置信度阈值确保不漏检
        detect_start = time.time()
        detect_results = detect_model(
            image, 
            conf=detect_conf,      # 低置信度阈值确保高召回率
            iou=iou_threshold,     # IoU阈值
            max_det=max_det,       # 最大检测数量
            agnostic_nms=True,     # 类别无关的NMS
            verbose=True
        )
        detect_time = time.time() - detect_start
        
        # 提取检测推理统计信息
        detect_stats = extract_inference_stats(detect_results, image.shape, detect_time)
        
        combined_results = []
        total_detections = 0
        successful_recognitions = 0
        
        for r in detect_results:
            boxes = r.boxes
            if boxes is not None:
                total_detections += len(boxes)
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    class_name = detect_model.names[cls]
                    
                    detection = DetectionResult(
                        class_id=cls,
                        class_name=class_name,
                        confidence=float(conf),
                        box=convert_yolo_box_to_dict(box)
                    )
                    
                    # 2. 区域裁剪：高质量ROI提取 - 适当扩大裁剪区域，包含更多上下文
                    try:
                        roi, expanded_bbox, original_bbox = extract_detection_region_advanced(
                            image, 
                            [float(x1), float(y1), float(x2), float(y2)]
                        )
                        
                        recognition = None
                        if roi.size > 0:
                            # 3. 人物识别：优化推理配置 - 调整尺寸、批量处理等参数
                            recog_start = time.time()
                            
                            # 根据ROI大小动态调整推理参数
                            roi_h, roi_w = roi.shape[:2]
                            
                            # 动态调整图像大小以优化识别效果
                            if min(roi_h, roi_w) < 320:
                                # 小图像使用较小的输入尺寸以避免过度缩放
                                imgsz = 320
                            elif min(roi_h, roi_w) < 640:
                                imgsz = 640
                            else:
                                # 大图像使用更高分辨率
                                imgsz = 800
                            
                            # 执行识别推理
                            recog_results = recog_model.predict(
                                source=roi,
                                imgsz=imgsz,          # 动态图像尺寸
                                conf=0.001,           # 极低阈值获取所有可能结果
                                iou=0.3,              # 较低IoU阈值保留更多候选
                                max_det=50,           # 增加最大检测数量
                                augment=True,         # 启用测试时增强
                                half=False,           # 使用全精度推理以提高准确性
                                verbose=False
                            )
                            recog_time = time.time() - recog_start
                            
                            # 4. 后处理：多维度过滤 - 利用置信度、相似度等综合判断
                            if recog_results and len(recog_results) > 0:
                                recog_result = recog_results[0]
                                if recog_result.boxes and len(recog_result.boxes) > 0:
                                    # 收集所有候选结果用于多维度分析
                                    candidates = []
                                    for box in recog_result.boxes:
                                        conf = float(box.conf[0])
                                        cls_id = int(box.cls[0])
                                        cls_name = recog_model.names[cls_id]
                                        x1_r, y1_r, x2_r, y2_r = box.xyxy[0].cpu().numpy()
                                        
                                        # 计算检测框面积（用于评估检测质量）
                                        box_area = (x2_r - x1_r) * (y2_r - y1_r)
                                        roi_area = roi_h * roi_w
                                        area_ratio = box_area / roi_area if roi_area > 0 else 0
                                        
                                        candidates.append({
                                            'cls_id': cls_id,
                                            'cls_name': cls_name,
                                            'confidence': conf,
                                            'bbox': [x1_r, y1_r, x2_r, y2_r],
                                            'area_ratio': area_ratio,
                                            'box_obj': box  # 保存原始的 YOLO box 对象
                                        })
                                    
                                    # 多维度评分系统
                                    def calculate_composite_score(candidate):
                                        """
                                        计算综合评分，考虑多个维度：
                                        - 置信度权重: 0.6
                                        - 面积比例权重: 0.3 (合理的面积比例得分更高)
                                        - 边界位置权重: 0.1 (避免边缘检测)
                                        """
                                        conf_score = candidate['confidence']
                                        
                                        # 面积比例评分 (0.1-0.8之间最优)
                                        area_ratio = candidate['area_ratio']
                                        if 0.1 <= area_ratio <= 0.8:
                                            area_score = 1.0
                                        elif area_ratio < 0.1:
                                            area_score = area_ratio / 0.1  # 线性衰减
                                        else:
                                            area_score = max(0, 2.0 - area_ratio)  # 超过0.8开始衰减
                                        
                                        # 边界位置评分 (避免贴边的检测)
                                        x1, y1, x2, y2 = candidate['bbox']
                                        margin_score = 1.0
                                        if x1 < 5 or y1 < 5 or x2 > (roi_w - 5) or y2 > (roi_h - 5):
                                            margin_score = 0.8  # 贴边检测降低评分
                                        
                                        # 综合评分
                                        composite_score = (
                                            conf_score * 0.6 +
                                            area_score * 0.3 +
                                            margin_score * 0.1
                                        )
                                        
                                        return composite_score
                                    
                                    # 为所有候选添加综合评分
                                    for candidate in candidates:
                                        candidate['composite_score'] = calculate_composite_score(candidate)
                                    
                                    # 按综合评分排序
                                    candidates.sort(key=lambda x: x['composite_score'], reverse=True)
                                    
                                    # 选择最佳候选
                                    if candidates:
                                        best_candidate = candidates[0]
                                        
                                        print(f"  区域 [{original_bbox[0]},{original_bbox[1]},{original_bbox[2]},{original_bbox[3]}] 识别结果:")
                                        print(f"    ROI尺寸: {roi_w}x{roi_h}, 推理尺寸: {imgsz}")
                                        print(f"    最佳候选: {best_candidate['cls_name']} (综合评分: {best_candidate['composite_score']:.3f})")
                                        
                                        # 显示前3个候选的详细信息
                                        for i, candidate in enumerate(candidates[:3]):
                                            print(f"    Top{i+1}: {candidate['cls_name']} "
                                                f"(置信度:{candidate['confidence']:.3f}, "
                                                f"面积比:{candidate['area_ratio']:.3f}, "
                                                f"综合评分:{candidate['composite_score']:.3f})")
                                        
                                        # 创建识别结果 - 将ROI坐标转换为原图坐标
                                        recognition = RecognitionResult(
                                            class_id=best_candidate['cls_id'],
                                            class_name=best_candidate['cls_name'],
                                            confidence=float(best_candidate['composite_score']),  # 使用综合评分作为最终置信度
                                            box=convert_roi_box_to_original_coords(
                                                best_candidate['box_obj'], 
                                                expanded_bbox, 
                                                image.shape
                                            )  # 转换ROI坐标为原图坐标
                                        )
                                        
                                        # 判断是否达到识别阈值
                                        if best_candidate['composite_score'] >= recog_conf:
                                            successful_recognitions += 1
                                            print(f"    ✓ 识别成功 (综合评分 {best_candidate['composite_score']:.3f} >= 阈值 {recog_conf}) - {recog_time*1000:.1f}ms")
                                        else:
                                            print(f"    ✗ 识别失败 (综合评分 {best_candidate['composite_score']:.3f} < 阈值 {recog_conf}) - {recog_time*1000:.1f}ms")
                                else:
                                    print(f"  区域 [{original_bbox[0]},{original_bbox[1]},{original_bbox[2]},{original_bbox[3]}] 未检测到任何角色")
                            else:
                                print(f"  区域 [{original_bbox[0]},{original_bbox[1]},{original_bbox[2]},{original_bbox[3]}] 识别失败")

                    except Exception as e:
                        print(f"识别失败: {str(e)}")
                        recognition = None
                    
                    combined = CombinedResult(
                        detection=detection,
                        recognition=recognition
                    )
                    combined_results.append(combined)
        
        processing_time = time.time() - start_time
        
        # 打印详细检测和识别信息
        print(f"检测+识别完成:")
        print(f"  - 图像尺寸: {image.shape[1]}x{image.shape[0]}")
        print(f"  - 检测目标数量: {total_detections}")
        print(f"  - 成功识别数量: {successful_recognitions}")
        print(f"  - 检测置信度阈值: {detect_conf}")
        print(f"  - 识别置信度阈值: {recog_conf}")
        print(f"  - 检测预处理时间: {detect_stats.preprocess_time:.1f}ms")
        print(f"  - 检测推理时间: {detect_stats.inference_time:.1f}ms")
        print(f"  - 检测后处理时间: {detect_stats.postprocess_time:.1f}ms")
        print(f"  - 总处理时间: {processing_time*1000:.1f}ms")
        
        # 生成包含角色名称的详细消息
        message_parts = [f"检测和识别完成，处理了 {len(combined_results)} 个目标"]
        if successful_recognitions > 0:
            message_parts.append(f"成功识别 {successful_recognitions} 个")
        
        # 添加识别到的角色名称列表，使用综合评分系统
        recognized_characters = []
        potential_characters = []
        for result in combined_results:
            if result.recognition:
                if result.recognition.confidence >= recog_conf:
                    recognized_characters.append(f"{result.recognition.class_name}({result.recognition.confidence:.2f})")
                else:
                    # 即使低于阈值，也显示潜在匹配结果
                    potential_characters.append(f"{result.recognition.class_name}({result.recognition.confidence:.2f})★")
        
        if recognized_characters:
            message_parts.append(f"识别角色: {', '.join(recognized_characters)}")
        elif potential_characters:
            message_parts.append(f"检测到可能角色: {', '.join(potential_characters[:3])}")  # 只显示前3个
        
        final_message = "，".join(message_parts)
        
        return APIResponse(
            success=True,
            message=final_message,
            results=combined_results,
            processing_time=processing_time,
            inference_stats=detect_stats
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检测和识别失败: {str(e)}")

# 健康检查端点
@app.get("/health")
async def health_check():
    """检查服务状态"""
    return {
        "status": "healthy",
        "detect_model_loaded": detect_model is not None,
        "recog_model_loaded": recog_model is not None,
        "timestamp": time.time()
    }

# 获取模型信息
@app.get("/model_info")
async def get_model_info():
    """获取模型信息"""
    info = {
        "detect_model": {
            "loaded": detect_model is not None,
            "path": DETECT_MODEL_PATH,
            "classes": detect_model.names if detect_model else None
        },
        "recog_model": {
            "loaded": recog_model is not None,
            "path": RECOG_MODEL_PATH,
            "classes": recog_model.names if recog_model else None
        }
    }
    return info

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False
    )
