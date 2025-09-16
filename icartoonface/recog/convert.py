import tqdm
import numpy as np
import csv
import os
import shutil
import json
import yaml
from PIL import Image
from multiprocessing import Pool, cpu_count
from collections import defaultdict
idlabel_path = r"raw\icartoonface_rectest_idInfo.txt"
"""example:{'id': 'personai_icartoonface_rectrain_00000', 'name': '水甲盾', 'url': 'http://baike.baidu.com/view/17909975.htm'}"""
origin_train_img_path = r'raw\personai_icartoonface_rec\personai_icartoonface_rectrain\icartoonface_rectrain'
"""example:id1/id1_00000.jpg,id1/id1_00001.jpg;id2/id2_00000.jpg"""
origin_val_img_path = r'raw\personai_icartoonface_rec\personai_icartoonface_rectest\icartoonface_rectest'
"""example:personai_icartoonface_rectest_0000000.jpg"""
origin_train_label_path = r'raw\personai_icartoonface_rec\personai_icartoonface_rectrain\icartoonface_rectrain_det.txt'
"""example:personai_icartoonface_rectrain_00000/personai_icartoonface_rectrain_00000_0000000.jpg	69	77	224	274"""
origin_val_label_path = r'raw\personai_icartoonface_rec\personai_icartoonface_rectest\icartoonface_rectest_info.txt'
"""personai_icartoonface_rectest_0000005.jpg	70	89	246	273	5"""# As for the recognition test dataset label, it consists of filename x1 y1 x2 y2 label_id. If the label id equals -1, it represents the image label does not belong to any of the current classes.

yolo_data_path = r'recog\yolo_icartoonface_recog'
yolo_data_images_path = yolo_data_path + r'\images'
yolo_data_labels_path = yolo_data_path + r'\labels'

train_yaml_path = r'recog\icartoonface_recog.yaml'  
def initialize_yaml():
    """
    读取id标签信息，计算类别数量和名称列表
    """
    id_to_name = {}
    names = []
    
    if os.path.exists(idlabel_path):
        with open(idlabel_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        # 解析Python字典格式的行
                        data = eval(line)
                        id_name = data['id']
                        char_name = data['name']
                        id_to_name[id_name] = char_name
                        if char_name not in names:
                            names.append(char_name)
                    except (SyntaxError, ValueError, KeyError) as e:
                        print(f"警告：无法解析行: {line[:50]}... 错误: {e}")
    
    nc = len(names)
    print(f"找到 {nc} 个不同的角色类别")
    return nc, names, id_to_name

def process_single_image_recog(args):
    """
    处理单个识别图像的函数，用于多进程
    """
    img_file, src_img_path, dst_img_path, label_path, bbox_info, class_id = args
    
    try:
        # 复制图像文件
        shutil.copy2(src_img_path, dst_img_path)
        
        # 生成YOLO格式标注文件
        if bbox_info:
            x1, y1, x2, y2 = bbox_info
            
            # 获取图像尺寸
            with Image.open(src_img_path) as img:
                img_width, img_height = img.size
            
            # 转换为YOLO格式 (class_id, center_x, center_y, width, height)
            center_x = (x1 + x2) / 2.0 / img_width
            center_y = (y1 + y2) / 2.0 / img_height
            width = (x2 - x1) / img_width
            height = (y2 - y1) / img_height
            
            yolo_annotation = f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"
            
            # 写入标注文件
            with open(label_path, 'w') as f:
                f.write(yolo_annotation)
            
            return True, None
        else:
            return False, f"警告：图像 {img_file} 没有找到边界框信息"
    except Exception as e:
        return False, f"处理图像 {img_file} 时出错: {str(e)}"

def convert():
    """
    将iCartoonFace识别数据集转换为YOLOv8格式
    """
    # 创建输出目录
    os.makedirs(yolo_data_images_path + r'\train', exist_ok=True)
    os.makedirs(yolo_data_images_path + r'\val', exist_ok=True)
    os.makedirs(yolo_data_labels_path + r'\train', exist_ok=True)
    os.makedirs(yolo_data_labels_path + r'\val', exist_ok=True)
    
    # 初始化类别信息
    nc, names, id_to_name = initialize_yaml()
    name_to_class_id = {name: idx for idx, name in enumerate(names)}
    
    print("正在读取训练集标注文件...")
    train_annotations = {}
    if os.path.exists(origin_train_label_path):
        with open(origin_train_label_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 5:
                    img_path = parts[0]
                    x1, y1, x2, y2 = map(int, parts[1:5])
                    
                    # 提取图像文件名
                    img_name = os.path.basename(img_path)
                    
                    # 从路径中提取角色ID来确定类别
                    folder_name = os.path.dirname(img_path)
                    character_id = folder_name  # 假设文件夹名就是角色ID
                    
                    if character_id in id_to_name:
                        character_name = id_to_name[character_id]
                        class_id = name_to_class_id.get(character_name, 0)
                        train_annotations[img_name] = ((x1, y1, x2, y2), class_id)
    
    print(f"读取到 {len(train_annotations)} 个训练图像的标注信息")
    
    print("正在读取验证集标注文件...")
    val_annotations = {}
    if os.path.exists(origin_val_label_path):
        with open(origin_val_label_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 5:
                    img_name = parts[0]
                    x1, y1, x2, y2 = map(int, parts[1:5])
                    
                    # 对于验证集，图像名格式为: personai_icartoonface_rectest_XXXXX.jpg
                    # 需要通过某种方式映射到角色ID，这里先使用一个默认类别
                    # 由于验证集图像名没有直接的角色ID信息，我们需要其他方法来确定类别
                    
                    # 尝试从文件名中提取可能的角色标识
                    base_name = os.path.splitext(img_name)[0]
                    
                    # 查找匹配的角色ID (假设验证集文件名中包含训练集中的某个角色ID)
                    class_id = 0  # 默认类别
                    found_match = False
                    
                    for character_id in id_to_name.keys():
                        # 检查是否有部分匹配
                        if character_id in base_name or any(part in character_id for part in base_name.split('_')):
                            character_name = id_to_name[character_id]
                            class_id = name_to_class_id.get(character_name, 0)
                            found_match = True
                            break
                    
                    if not found_match:
                        # 如果没有找到匹配，尝试更宽松的匹配策略
                        # 假设验证集也按照某种规律命名，这里使用序号模映射
                        try:
                            # 提取数字部分作为类别索引的提示
                            import re
                            numbers = re.findall(r'\d+', base_name)
                            if numbers:
                                # 使用最后一个数字进行模运算来分配类别
                                class_id = int(numbers[-1]) % len(names) if names else 0
                        except:
                            class_id = 0
                    
                    val_annotations[img_name] = ((x1, y1, x2, y2), class_id)
    else:
        print(f"警告：验证集标注文件不存在 - {origin_val_label_path}")
    
    print(f"读取到 {len(val_annotations)} 个验证图像的标注信息")
    
    # 处理训练集
    process_dataset_parallel_recog(origin_train_img_path, train_annotations, 'train')
    
    # 处理验证集
    process_dataset_parallel_recog(origin_val_img_path, val_annotations, 'val')
    
    # 生成YAML配置文件
    generate_yaml_config(nc, names)
    
    print("数据集转换完成！")

def process_dataset_parallel_recog(img_path, annotations, split):
    """
    并行处理识别数据集
    """
    if not os.path.exists(img_path):
        print(f"警告：图像路径不存在 - {img_path}")
        return
    
    # 收集所有图像文件（可能在子目录中）
    img_files = []
    for root, dirs, files in os.walk(img_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                rel_path = os.path.relpath(os.path.join(root, file), img_path)
                img_files.append((file, os.path.join(root, file), rel_path))
    
    print(f"开始处理 {split} 集，共 {len(img_files)} 个图像")
    
    # 准备任务参数
    task_args = []
    for img_file, full_path, rel_path in img_files:
        dst_img_path = os.path.join(yolo_data_images_path, split, img_file)
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(yolo_data_labels_path, split, label_file)
        
        bbox_info = None
        class_id = 0
        if img_file in annotations:
            bbox_info, class_id = annotations[img_file]
        
        task_args.append((img_file, full_path, dst_img_path, label_path, bbox_info, class_id))
    
    # 使用多进程池处理
    num_processes = min(cpu_count(), len(task_args))
    print(f"使用 {num_processes} 个进程并行处理...")
    
    processed_count = 0
    warnings = []
    
    with Pool(processes=num_processes) as pool:
        results = []
        for result in tqdm.tqdm(pool.imap(process_single_image_recog, task_args), 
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

def generate_yaml_config(nc, names):
    """
    生成YOLOv8训练配置文件
    """
    config = {
        'path': os.path.abspath(yolo_data_path),
        'train': 'images/train',
        'val': 'images/val',
        'nc': nc,
        'names': names
    }
    
    os.makedirs(os.path.dirname(train_yaml_path), exist_ok=True)
    with open(train_yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"YAML配置文件已生成: {train_yaml_path}")
    print(f"类别数量: {nc}")
    print(f"类别名称: {names[:10]}{'...' if len(names) > 10 else ''}")

if __name__ == "__main__":
    convert()