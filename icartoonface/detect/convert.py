import numpy as np
import csv
import os
import shutil
from PIL import Image
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

origin_train_img_path = 'raw/personai_icartoonface_det/personai_icartoonface_dettrain/icartoonface_dettrain'
origin_val_img_path = 'raw/personai_icartoonface_det/personai_icartoonface_detval'
origin_train_label_path = 'raw/personai_icartoonface_det/personai_icartoonface_dettrain_anno_updatedv1.0/personai_icartoonface_dettrain_anno_updatedv1.0.csv'
origin_val_label_path = 'eval/personai_icartoonface_detval.csv'
yolo_data_path = 'detect/yolo_icartoonface_detect'
yolo_data_images_path = os.path.join(yolo_data_path, 'images')
yolo_data_labels_path = os.path.join(yolo_data_path, 'labels')
"""
example,(x1, y1)是边界框左上角的坐标，(x2, y2)是右下角的坐标:
img1.jpg,x1,y1,x2,y2
img2.jpg,x1,y1,x2,y2

目标是转换成yolov8的训练验证格式
"""

def process_single_image(args):
    """
    处理单个图像的函数，用于多进程
    """
    img_file, src_img_path, dst_img_path, label_path, annotations_for_img = args
    
    try:
        # 复制图像文件
        shutil.copy2(src_img_path, dst_img_path)
        
        # 生成对应的标注文件
        if annotations_for_img:
            # 获取图像尺寸
            with Image.open(src_img_path) as img:
                img_width, img_height = img.size
            
            # 转换标注格式
            yolo_annotations = []
            for x1, y1, x2, y2 in annotations_for_img:
                # 转换为YOLO格式 (class_id, center_x, center_y, width, height)
                center_x = (x1 + x2) / 2.0 / img_width
                center_y = (y1 + y2) / 2.0 / img_height
                width = (x2 - x1) / img_width
                height = (y2 - y1) / img_height
                
                # 类别ID设为0（假设只有一个类别：人脸）
                yolo_annotations.append(f"0 {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
            
            # 写入标注文件
            with open(label_path, 'w') as f:
                f.write('\n'.join(yolo_annotations))
            
            return True, None
        else:
            return False, f"警告：图像 {img_file} 没有找到对应的标注"
    except Exception as e:
        return False, f"处理图像 {img_file} 时出错: {str(e)}"

def convert():
    """
    将iCartoonFace数据集转换为YOLOv8格式（并行版本）
    """
    # 清空输出目录
    if os.path.exists(yolo_data_path):
        print(f"正在清空输出目录: {yolo_data_path}")
        shutil.rmtree(yolo_data_path)
        print("输出目录已清空")
    # 创建输出目录
    os.makedirs(os.path.join(yolo_data_images_path, 'train'), exist_ok=True)
    os.makedirs(os.path.join(yolo_data_images_path, 'val'), exist_ok=True)
    os.makedirs(os.path.join(yolo_data_labels_path, 'train'), exist_ok=True)
    os.makedirs(os.path.join(yolo_data_labels_path, 'val'), exist_ok=True)
    
    # 读取标注文件
    print("正在读取训练集标注文件...")
    train_annotations = {}
    with open(origin_train_label_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        # next(reader)  # 没有表头，无需跳过
        for row in reader:
            if len(row) >= 5:
                img_name = row[0]
                x1, y1, x2, y2 = map(int, row[1:5])
                if img_name not in train_annotations:
                    train_annotations[img_name] = []
                train_annotations[img_name].append((x1, y1, x2, y2))
    
    print(f"读取到 {len(train_annotations)} 个训练图像的标注信息")
    
    # 读取验证集标注文件
    print("正在读取验证集标注文件...")
    val_annotations = {}
    if os.path.exists(origin_val_label_path):
        with open(origin_val_label_path, 'r', encoding='utf-8') as csvfile:
            reader = csv.reader(csvfile)
            # next(reader)  # 没有表头，无需跳过
            for row in reader:
                if len(row) >= 5:
                    img_name = row[0]
                    x1, y1, x2, y2 = map(int, row[1:5])
                    if img_name not in val_annotations:
                        val_annotations[img_name] = []
                    val_annotations[img_name].append((x1, y1, x2, y2))
        print(f"读取到 {len(val_annotations)} 个验证图像的标注信息")
    else:
        print(f"警告：验证集标注文件不存在 - {origin_val_label_path}")
    
    # 处理训练集
    process_dataset_parallel(origin_train_img_path, train_annotations, 'train')
    
    # 处理验证集
    process_dataset_parallel(origin_val_img_path, val_annotations, 'val')
    
    print("数据集转换完成！")

def process_dataset_parallel(img_path, annotations, split):
    """
    并行处理单个数据集分割（train或val）
    """
    if not os.path.exists(img_path):
        print(f"警告：图像路径不存在 - {img_path}")
        return
    
    img_files = [f for f in os.listdir(img_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"开始处理 {split} 集，共 {len(img_files)} 个图像")
    
    # 准备任务参数
    task_args = []
    for img_file in img_files:
        src_img_path = os.path.join(img_path, img_file)
        dst_img_path = os.path.join(yolo_data_images_path, split, img_file)
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(yolo_data_labels_path, split, label_file)
        annotations_for_img = annotations.get(img_file, [])
        
        task_args.append((img_file, src_img_path, dst_img_path, label_path, annotations_for_img))
    
    # 使用多进程池处理
    num_processes = min(cpu_count(), len(task_args))
    print(f"使用 {num_processes} 个进程并行处理...")
    
    processed_count = 0
    warnings = []
    
    with Pool(processes=num_processes) as pool:
        # 使用tqdm显示进度条
        results = []
        for result in tqdm(pool.imap(process_single_image, task_args), 
                          total=len(task_args), 
                          desc=f"处理{split}集"):
            results.append(result)
    
    # 统计结果
    for success, message in results:
        if success:
            processed_count += 1
        elif message:
            warnings.append(message)
    
    print(f"{split} 集处理完成，共处理 {processed_count} 个图像")
    if warnings:
        print(f"警告信息 ({len(warnings)} 条):")
        for warning in warnings[:5]:  # 只显示前5条警告
            print(f"  {warning}")
        if len(warnings) > 5:
            print(f"  ... 还有 {len(warnings) - 5} 条警告")

def process_dataset(img_path, annotations, split):
    """
    处理单个数据集分割（train或val）- 保留原始单线程版本作为备用
    """
    if not os.path.exists(img_path):
        print(f"警告：图像路径不存在 - {img_path}")
        return
    
    img_files = [f for f in os.listdir(img_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    processed_count = 0
    
    for img_file in img_files:
        src_img_path = os.path.join(img_path, img_file)
        dst_img_path = os.path.join(yolo_data_images_path, split, img_file)
        
        # 复制图像文件
        shutil.copy2(src_img_path, dst_img_path)
        
        # 生成对应的标注文件
        if img_file in annotations:
            label_file = os.path.splitext(img_file)[0] + '.txt'
            label_path = os.path.join(yolo_data_labels_path, split, label_file)
            
            # 获取图像尺寸
            with Image.open(src_img_path) as img:
                img_width, img_height = img.size
            
            # 转换标注格式
            yolo_annotations = []
            for x1, y1, x2, y2 in annotations[img_file]:
                # 转换为YOLO格式 (class_id, center_x, center_y, width, height)
                center_x = (x1 + x2) / 2.0 / img_width
                center_y = (y1 + y2) / 2.0 / img_height
                width = (x2 - x1) / img_width
                height = (y2 - y1) / img_height
                
                # 类别ID设为0（假设只有一个类别：人脸）
                yolo_annotations.append(f"0 {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
            
            # 写入标注文件
            with open(label_path, 'w') as f:
                f.write('\n'.join(yolo_annotations))
            
            processed_count += 1
        else:
            print(f"警告：图像 {img_file} 没有找到对应的标注")
    
    print(f"{split} 集处理完成，共处理 {processed_count} 个图像")

if __name__ == "__main__":
    convert()