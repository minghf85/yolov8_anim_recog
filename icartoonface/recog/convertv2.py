import tqdm
import numpy as np
import csv
import os
import shutil
import json
import yaml
import random
from PIL import Image
from multiprocessing import Pool, cpu_count
from collections import defaultdict

idlabel_path = "raw/personai_icartoonface_rec/icartoonface_rec_idInfo.txt"
"""example:{'id': 'personai_icartoonface_rectrain_00000', 'name': '水甲盾', 'url': 'http://baike.baidu.com/view/17909975.htm'}"""
origin_train_img_path = 'raw/personai_icartoonface_rec/personai_icartoonface_rectrain/icartoonface_rectrain'
"""example:id1/id1_00000.jpg,id1/id1_00001.jpg;id2/id2_00000.jpg"""

origin_train_label_path = 'raw/personai_icartoonface_rec/personai_icartoonface_rectrain/icartoonface_rectrain_det.txt'
"""example:personai_icartoonface_rectrain_00000/personai_icartoonface_rectrain_00000_0000000.jpg	69	77	224	274"""
yolo_data_path = 'recog/yolo_icartoonface_recog'
yolo_data_images_path = os.path.join(yolo_data_path, 'images')
yolo_data_labels_path = os.path.join(yolo_data_path, 'labels')

train_yaml_path = 'recog/icartoonface_recog.yaml'

# 设置随机种子确保结果可复现
random.seed(42)
np.random.seed(42)

def initialize_yaml():
    """
    读取id标签信息，计算类别数量和名称列表
    """
    id_to_name = {}
    names = []
    if os.path.exists(idlabel_path):
        with open(idlabel_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = eval(line.strip())
                    char_id = data.get('id', '').strip()
                    char_name = data.get('name', '').strip()
                    if char_id and char_name:
                        id_to_name[char_id] = char_name
                        names.append(char_name)
                except Exception as e:
                    print(f"解析行时出错: {line.strip()} - 错误: {str(e)}")
    nc = len(names)
    print(f"找到 {nc} 个不同的角色类别")
    print(f"成功解析 {len(id_to_name)} 个角色ID映射")
    
    # 显示前几个角色作为验证
    if names:
        print(f"前5个角色: {names[:5]}")
    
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
    将iCartoonFace识别数据集转换为YOLOv8格式，从训练集按8:2比例划分训练和验证集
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
    
    # 初始化类别信息
    nc, names, id_to_name = initialize_yaml()
    name_to_class_id = {name: idx for idx, name in enumerate(names)}
    
    print("正在读取训练集标注文件...")
    all_annotations = {}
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
                        all_annotations[img_name] = ((x1, y1, x2, y2), class_id, character_id)
    
    print(f"读取到 {len(all_annotations)} 个图像的标注信息")
    
    # 按角色分组，确保同一角色的图像不会同时出现在训练集和验证集中
    character_groups = defaultdict(list)
    for img_name, (bbox, class_id, character_id) in all_annotations.items():
        character_groups[character_id].append(img_name)
    
    print(f"共有 {len(character_groups)} 个不同角色")
    
    # 按8:2比例划分训练集和验证集，确保每个角色在训练集和验证集中都有图像
    train_annotations = {}
    val_annotations = {}
    
    characters_with_insufficient_data = []
    
    for character_id, img_list in character_groups.items():
        # 打乱该角色的图像列表
        random.shuffle(img_list)
        
        # 如果该角色图像数量太少（少于2张），全部放入训练集
        if len(img_list) < 2:
            characters_with_insufficient_data.append(character_id)
            for img_name in img_list:
                bbox, class_id, _ = all_annotations[img_name]
                train_annotations[img_name] = (bbox, class_id)
        else:
            # 计算训练集大小（80%，但至少保证验证集有1张图像）
            train_size = max(1, int(len(img_list) * 0.8))
            # 确保验证集至少有1张图像
            if train_size >= len(img_list):
                train_size = len(img_list) - 1
            
            # 分配到训练集和验证集
            train_imgs = img_list[:train_size]
            val_imgs = img_list[train_size:]
            
            # 添加到对应的标注字典中
            for img_name in train_imgs:
                bbox, class_id, _ = all_annotations[img_name]
                train_annotations[img_name] = (bbox, class_id)
            
            for img_name in val_imgs:
                bbox, class_id, _ = all_annotations[img_name]
                val_annotations[img_name] = (bbox, class_id)
    
    # 统计类别分布
    train_classes = set()
    val_classes = set()
    for bbox, class_id in train_annotations.values():
        train_classes.add(class_id)
    for bbox, class_id in val_annotations.values():
        val_classes.add(class_id)
    
    print(f"训练集: {len(train_annotations)} 个图像，包含 {len(train_classes)} 个类别")
    print(f"验证集: {len(val_annotations)} 个图像，包含 {len(val_classes)} 个类别")
    print(f"划分比例: {len(train_annotations)/(len(train_annotations)+len(val_annotations)):.2%} : {len(val_annotations)/(len(train_annotations)+len(val_annotations)):.2%}")
    
    if characters_with_insufficient_data:
        print(f"警告：{len(characters_with_insufficient_data)} 个角色图像数量不足2张，全部放入训练集")
        print(f"只在训练集中的类别数量: {len(train_classes - val_classes)}")
    
    # 处理训练集和验证集
    process_dataset_parallel_recog(origin_train_img_path, train_annotations, 'train')
    process_dataset_parallel_recog(origin_train_img_path, val_annotations, 'val')
    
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
    
    # 收集annotations中存在的图像文件
    img_files = []
    for root, dirs, files in os.walk(img_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')) and file in annotations:
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, img_path)
                img_files.append((file, full_path, rel_path))
    
    print(f"开始处理 {split} 集，共 {len(img_files)} 个图像（匹配annotations中的图像）")
    
    # 准备任务参数
    task_args = []
    for img_file, full_path, rel_path in img_files:
        dst_img_path = os.path.join(yolo_data_images_path, split, img_file)
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(yolo_data_labels_path, split, label_file)
        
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