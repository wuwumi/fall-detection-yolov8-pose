"""
使用 UR Fall Detection Dataset 评估跌倒检测系统性能
输出：准确率、精确率、召回率、F1分数
"""
import os
import cv2
import math
import numpy as np
from collections import deque
from ultralytics import YOLO

# ==================== 配置 ====================
MODEL_PATH  = './model/yolov8n-pose.pt'
DATASET_DIR = 'D:/ur_fall_dataset'
# 每个序列最多取多少帧（加快速度，设为 None 则全取）
MAX_FRAMES_PER_SEQ = 30
# ==============================================

model = YOLO(MODEL_PATH)


def calculate_center_point(keypoints, indices):
    total_x, total_y, count = 0, 0, 0
    for idx in indices:
        if keypoints[idx][0] > 0 and keypoints[idx][1] > 0:
            total_x += keypoints[idx][0]
            total_y += keypoints[idx][1]
            count += 1
    return (total_x / count, total_y / count) if count > 0 else None


def compute_fall_score(angle, cy, wy, aspect_ratio, hip_height_ratio, conf_row):
    def avg_conf(idxs):
        vals = [float(conf_row[j]) for j in idxs if float(conf_row[j]) > 0]
        return float(np.mean(vals)) if vals else 0.0
    w1, s1 = avg_conf([5,6,11,12]), min(angle/60.0, 1.0)
    w2, s2 = avg_conf([5,6,11,12]), 1.0 if cy > wy else 0.0
    w3, s3 = avg_conf([3,4,11,12]), min(aspect_ratio/0.6, 1.0)
    w4, s4 = avg_conf([0,11,12]),   max(0.0, 1.0 - hip_height_ratio/0.35)
    total_w = w1+w2+w3+w4
    return (w1*s1+w2*s2+w3*s3+w4*s4)/total_w if total_w > 0 else 0.0


def detect_fall(frame, hip_history=None):
    """对单帧进行检测，返回是否跌倒"""
    results = model(frame, verbose=False)
    for result in results:
        if result.keypoints is None:
            continue
        try:
            kps   = result.keypoints.xy.cpu().numpy()
            confs = result.keypoints.conf.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
            if boxes is None or len(boxes) == 0:
                continue
            for i, pk in enumerate(kps):
                if pk.size == 0:
                    continue
                lhx, lhy = pk[11];  rhx, rhy = pk[12]
                if lhx<=0 and lhy<=0 and rhx<=0 and rhy<=0:
                    continue
                # 倾角
                cp = calculate_center_point(pk, [5,6])
                wp = calculate_center_point(pk, [11,12])
                if cp and wp:
                    cx,cy = cp;  wx,wy = wp
                    v1=(0,wy-cy); v2=(wx-cx,wy-cy)
                    dot=v1[0]*v2[0]+v1[1]*v2[1]
                    n1=math.hypot(*v1); n2=math.hypot(*v2)
                    angle=math.degrees(math.acos(dot/(n1*n2))) if n1>0 and n2>0 else 0
                else:
                    angle=0; cy=wy=0
                # 宽高比
                vpts=[pk[j] for j in [3,4,11,12] if pk[j][0]>0 and pk[j][1]>0]
                if vpts:
                    xs=[p[0] for p in vpts]; ys=[p[1] for p in vpts]
                    ar=(max(xs)-min(xs))/(max(ys)-min(ys)) if (max(ys)-min(ys))>0 else 0
                else:
                    ar=0
                # 头髋距
                x1b,y1b,x2b,y2b=boxes[i]; bh=y2b-y1b
                nose_y=pk[0][1]
                avg_hip_y=(lhy+rhy)/2 if lhy>0 and rhy>0 else (lhy if lhy>0 else rhy)
                hhr=abs(avg_hip_y-nose_y)/bh if nose_y>0 and avg_hip_y>0 and bh>0 else 1.0
                # 时序
                temporal=False
                if hip_history is not None and avg_hip_y>0:
                    hip_history.append(float(avg_hip_y))
                    if len(hip_history)>=5:
                        vel=(hip_history[-1]-hip_history[-5])/5.0
                        temporal=vel>bh*0.015
                # 评分
                score=compute_fall_score(angle,cy,wy,ar,hhr,confs[i])
                if score>0.45 or temporal:
                    return True, hip_history
        except Exception:
            continue
    return False, hip_history


def get_image_paths(seq_dir, max_frames):
    """获取序列中的图片路径"""
    imgs = []
    for root, _, files in os.walk(seq_dir):
        for f in sorted(files):
            if f.lower().endswith(('.png','.jpg','.jpeg')):
                imgs.append(os.path.join(root, f))
    if max_frames:
        # 均匀采样
        step = max(1, len(imgs)//max_frames)
        imgs = imgs[::step][:max_frames]
    return imgs


def evaluate():
    TP = FP = TN = FN = 0

    sequences = sorted(os.listdir(DATASET_DIR))
    seq_dirs  = [s for s in sequences if os.path.isdir(os.path.join(DATASET_DIR, s))]
    total_seq = len(seq_dirs)

    print(f"共找到 {total_seq} 个序列，开始评估...\n")

    for si, seq_name in enumerate(seq_dirs, 1):
        is_fall_seq = seq_name.startswith('fall')   # 真实标签
        seq_path    = os.path.join(DATASET_DIR, seq_name)
        img_paths   = get_image_paths(seq_path, MAX_FRAMES_PER_SEQ)

        if not img_paths:
            continue

        hip_history   = deque(maxlen=10)
        fall_detected = False

        for img_path in img_paths:
            frame = cv2.imread(img_path)
            if frame is None:
                continue
            detected, hip_history = detect_fall(frame, hip_history)
            if detected:
                fall_detected = True
                break   # 序列中只要检测到一帧跌倒即判定为跌倒序列

        # 统计
        if is_fall_seq and fall_detected:     TP += 1
        elif is_fall_seq and not fall_detected: FN += 1
        elif not is_fall_seq and fall_detected: FP += 1
        else:                                   TN += 1

        label   = "跌倒" if is_fall_seq else "正常"
        predict = "跌倒" if fall_detected else "正常"
        result  = "✓" if (is_fall_seq == fall_detected) else "✗"
        print(f"[{si:02d}/{total_seq}] {seq_name:<30}  真实:{label}  预测:{predict}  {result}")

    # 计算指标
    accuracy  = (TP+TN)/(TP+TN+FP+FN) if (TP+TN+FP+FN)>0 else 0
    precision = TP/(TP+FP) if (TP+FP)>0 else 0
    recall    = TP/(TP+FN) if (TP+FN)>0 else 0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0

    print("\n" + "="*50)
    print("评估结果")
    print("="*50)
    print(f"TP（正确检测跌倒）: {TP}")
    print(f"TN（正确识别正常）: {TN}")
    print(f"FP（误报/误检）   : {FP}")
    print(f"FN（漏检）        : {FN}")
    print("-"*50)
    print(f"准确率  Accuracy : {accuracy*100:.2f}%")
    print(f"精确率  Precision: {precision*100:.2f}%")
    print(f"召回率  Recall   : {recall*100:.2f}%")
    print(f"F1 分数  F1-Score: {f1*100:.2f}%")
    print("="*50)
    print("\n以上数据可直接用于论文实验结果章节。")


def evaluate_threshold(threshold):
    """用指定阈值跑一次评估，返回各项指标"""
    TP = FP = TN = FN = 0
    sequences = sorted(os.listdir(DATASET_DIR))
    seq_dirs  = [s for s in sequences if os.path.isdir(os.path.join(DATASET_DIR, s))]

    for seq_name in seq_dirs:
        is_fall_seq = seq_name.startswith('fall')
        seq_path    = os.path.join(DATASET_DIR, seq_name)
        img_paths   = get_image_paths(seq_path, MAX_FRAMES_PER_SEQ)
        if not img_paths:
            continue

        hip_history   = deque(maxlen=10)
        fall_detected = False

        for img_path in img_paths:
            frame = cv2.imread(img_path)
            if frame is None:
                continue
            # 用指定阈值检测
            results = model(frame, verbose=False)
            detected = False
            for result in results:
                if result.keypoints is None:
                    continue
                try:
                    kps   = result.keypoints.xy.cpu().numpy()
                    confs = result.keypoints.conf.cpu().numpy()
                    boxes = result.boxes.xyxy.cpu().numpy().astype(int) if result.boxes else None
                    if boxes is None or len(boxes) == 0:
                        continue
                    for i, pk in enumerate(kps):
                        if pk.size == 0:
                            continue
                        lhx,lhy=pk[11]; rhx,rhy=pk[12]
                        if lhx<=0 and lhy<=0 and rhx<=0 and rhy<=0:
                            continue
                        cp=calculate_center_point(pk,[5,6])
                        wp=calculate_center_point(pk,[11,12])
                        if cp and wp:
                            cx,cy=cp; wx,wy=wp
                            v1=(0,wy-cy); v2=(wx-cx,wy-cy)
                            dot=v1[0]*v2[0]+v1[1]*v2[1]
                            n1=math.hypot(*v1); n2=math.hypot(*v2)
                            angle=math.degrees(math.acos(dot/(n1*n2))) if n1>0 and n2>0 else 0
                        else:
                            angle=0; cy=wy=0
                        vpts=[pk[j] for j in [3,4,11,12] if pk[j][0]>0 and pk[j][1]>0]
                        ar=(max([p[0] for p in vpts])-min([p[0] for p in vpts]))/(max([p[1] for p in vpts])-min([p[1] for p in vpts])) if vpts and (max([p[1] for p in vpts])-min([p[1] for p in vpts]))>0 else 0
                        x1b,y1b,x2b,y2b=boxes[i]; bh=y2b-y1b
                        nose_y=pk[0][1]
                        avg_hip_y=(lhy+rhy)/2 if lhy>0 and rhy>0 else (lhy if lhy>0 else rhy)
                        hhr=abs(avg_hip_y-nose_y)/bh if nose_y>0 and avg_hip_y>0 and bh>0 else 1.0
                        temporal=False
                        if avg_hip_y>0:
                            hip_history.append(float(avg_hip_y))
                            if len(hip_history)>=5:
                                vel=(hip_history[-1]-hip_history[-5])/5.0
                                temporal=vel>bh*0.015
                        score=compute_fall_score(angle,cy,wy,ar,hhr,confs[i])
                        if score > threshold or temporal:
                            detected = True
                            break
                except Exception:
                    continue
                if detected:
                    break
            if detected:
                fall_detected = True
                break

        if is_fall_seq and fall_detected:       TP += 1
        elif is_fall_seq and not fall_detected: FN += 1
        elif not is_fall_seq and fall_detected: FP += 1
        else:                                   TN += 1

    accuracy  = (TP+TN)/(TP+TN+FP+FN) if (TP+TN+FP+FN)>0 else 0
    precision = TP/(TP+FP) if (TP+FP)>0 else 0
    recall    = TP/(TP+FN) if (TP+FN)>0 else 0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0
    return dict(threshold=threshold, TP=TP, TN=TN, FP=FP, FN=FN,
                accuracy=accuracy, precision=precision, recall=recall, f1=f1)


def compare_thresholds():
    thresholds = [0.35, 0.45, 0.55, 0.65, 0.75]
    print("阈值对比实验\n" + "="*75)
    print(f"{'阈值':>6}  {'准确率':>8}  {'精确率':>8}  {'召回率':>8}  {'F1':>8}  {'TP':>4}{'TN':>4}{'FP':>4}{'FN':>4}")
    print("-"*75)
    results = []
    for t in thresholds:
        print(f"  测试阈值 {t} ...", end="\r")
        r = evaluate_threshold(t)
        results.append(r)
        print(f"  {r['threshold']:>4}   {r['accuracy']*100:>7.2f}%  {r['precision']*100:>7.2f}%  {r['recall']*100:>7.2f}%  {r['f1']*100:>7.2f}%  {r['TP']:>4}{r['TN']:>4}{r['FP']:>4}{r['FN']:>4}")
    print("="*75)
    best = max(results, key=lambda x: x['f1'])
    print(f"\n最优阈值：{best['threshold']}  F1={best['f1']*100:.2f}%  准确率={best['accuracy']*100:.2f}%")
    print("\n以上对比表可直接用于论文实验分析章节。")


def evaluate_ablation(mode):
    """
    消融实验，mode 取值：
      'baseline'  : 原始OR逻辑（4特征直接OR判断，无加权，无时序）
      'inno1'     : 仅创新点1（置信度加权评分，无时序）
      'inno2'     : 仅创新点2（原始OR逻辑 + 时序速度）
      'full'      : 完整系统（加权评分 + 时序速度）
    """
    TP = FP = TN = FN = 0
    sequences = sorted(os.listdir(DATASET_DIR))
    seq_dirs  = [s for s in sequences if os.path.isdir(os.path.join(DATASET_DIR, s))]

    for seq_name in seq_dirs:
        is_fall_seq = seq_name.startswith('fall')
        seq_path    = os.path.join(DATASET_DIR, seq_name)
        img_paths   = get_image_paths(seq_path, MAX_FRAMES_PER_SEQ)
        if not img_paths:
            continue

        hip_history   = deque(maxlen=10)
        fall_detected = False

        for img_path in img_paths:
            frame = cv2.imread(img_path)
            if frame is None:
                continue
            results = model(frame, verbose=False)
            detected = False
            for result in results:
                if result.keypoints is None:
                    continue
                try:
                    kps   = result.keypoints.xy.cpu().numpy()
                    confs = result.keypoints.conf.cpu().numpy()
                    boxes = result.boxes.xyxy.cpu().numpy().astype(int) if result.boxes else None
                    if boxes is None or len(boxes) == 0:
                        continue
                    for i, pk in enumerate(kps):
                        if pk.size == 0:
                            continue
                        lhx,lhy=pk[11]; rhx,rhy=pk[12]
                        if lhx<=0 and lhy<=0 and rhx<=0 and rhy<=0:
                            continue
                        cp=calculate_center_point(pk,[5,6])
                        wp=calculate_center_point(pk,[11,12])
                        if cp and wp:
                            cx,cy=cp; wx,wy=wp
                            v1=(0,wy-cy); v2=(wx-cx,wy-cy)
                            dot=v1[0]*v2[0]+v1[1]*v2[1]
                            n1=math.hypot(*v1); n2=math.hypot(*v2)
                            angle=math.degrees(math.acos(dot/(n1*n2))) if n1>0 and n2>0 else 0
                        else:
                            angle=0; cy=wy=0
                        vpts=[pk[j] for j in [3,4,11,12] if pk[j][0]>0 and pk[j][1]>0]
                        ar=(max([p[0] for p in vpts])-min([p[0] for p in vpts]))/(max([p[1] for p in vpts])-min([p[1] for p in vpts])) if vpts and (max([p[1] for p in vpts])-min([p[1] for p in vpts]))>0 else 0
                        x1b,y1b,x2b,y2b=boxes[i]; bh=y2b-y1b
                        nose_y=pk[0][1]
                        avg_hip_y=(lhy+rhy)/2 if lhy>0 and rhy>0 else (lhy if lhy>0 else rhy)
                        hhr=abs(avg_hip_y-nose_y)/bh if nose_y>0 and avg_hip_y>0 and bh>0 else 1.0

                        # 时序速度（baseline和inno1不使用）
                        temporal = False
                        if mode in ('inno2', 'full') and avg_hip_y > 0:
                            hip_history.append(float(avg_hip_y))
                            if len(hip_history) >= 5:
                                vel = (hip_history[-1] - hip_history[-5]) / 5.0
                                temporal = vel > bh * 0.015

                        if mode == 'baseline':
                            # 原始OR逻辑：4个特征直接判断
                            detected = (angle > 60 or cy > wy or ar > 3/5 or hhr < 0.35)
                        elif mode == 'inno1':
                            # 仅创新点1：置信度加权评分，无时序
                            score = compute_fall_score(angle, cy, wy, ar, hhr, confs[i])
                            detected = score > 0.45
                        elif mode == 'inno2':
                            # 仅创新点2：原始OR逻辑 + 时序速度
                            detected = (angle > 60 or cy > wy or ar > 3/5 or hhr < 0.35) or temporal
                        else:  # full
                            # 完整系统：加权评分 + 时序速度
                            score = compute_fall_score(angle, cy, wy, ar, hhr, confs[i])
                            detected = score > 0.45 or temporal

                        if detected:
                            break
                except Exception:
                    continue
                if detected:
                    break
            if detected:
                fall_detected = True
                break

        if is_fall_seq and fall_detected:       TP += 1
        elif is_fall_seq and not fall_detected: FN += 1
        elif not is_fall_seq and fall_detected: FP += 1
        else:                                   TN += 1

    accuracy  = (TP+TN)/(TP+TN+FP+FN) if (TP+TN+FP+FN)>0 else 0
    precision = TP/(TP+FP) if (TP+FP)>0 else 0
    recall    = TP/(TP+FN) if (TP+FN)>0 else 0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0
    return dict(mode=mode, TP=TP, TN=TN, FP=FP, FN=FN,
                accuracy=accuracy, precision=precision, recall=recall, f1=f1)


def ablation_study():
    configs = [
        ('baseline', '原始OR逻辑（基线）        '),
        ('inno1',    '+ 创新点1（置信度加权融合）'),
        ('inno2',    '+ 创新点2（时序速度分析）  '),
        ('full',     '完整系统（创新点1+2）      '),
    ]
    print("\n消融实验结果\n" + "="*80)
    print(f"{'配置':<30}  {'准确率':>8}  {'精确率':>8}  {'召回率':>8}  {'F1':>8}  {'TP':>4}{'TN':>4}{'FP':>4}{'FN':>4}")
    print("-"*80)
    for mode, label in configs:
        print(f"  正在测试：{label}...", end="\r")
        r = evaluate_ablation(mode)
        print(f"  {label}  {r['accuracy']*100:>7.2f}%  {r['precision']*100:>7.2f}%  {r['recall']*100:>7.2f}%  {r['f1']*100:>7.2f}%  {r['TP']:>4}{r['TN']:>4}{r['FP']:>4}{r['FN']:>4}")
    print("="*80)
    print("\n以上消融实验结果可直接用于论文第4章实验分析。")


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'compare':
        compare_thresholds()
    elif len(sys.argv) > 1 and sys.argv[1] == 'ablation':
        ablation_study()
    else:
        evaluate()
