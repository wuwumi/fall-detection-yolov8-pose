import streamlit as st
import cv2
import numpy as np
import math
from collections import deque          # 创新点1：时序分析需要用到
from ultralytics import YOLO
import tempfile
import streamlit.components.v1 as components


# 加载模型
model = YOLO('./model/yolov8n-pose.pt')
USER_CREDENTIALS = {
    "admin": "admin123",
    "user": "pass123"
}

JOINT_NAMES = [
    "鼻子", "左眼", "右眼", "左耳", "右耳", "左肩", "右肩",
    "左肘", "右肘", "左腕", "右腕", "左髋", "右髋",
    "左膝", "右膝", "左踝", "右踝"
]

skeleton = [
    [16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12], [7, 13], [6, 7],
    [6, 8], [7, 9], [8, 10], [9, 11], [2, 3], [1, 2], [1, 3], [2, 4], [3, 5],
    [4, 6], [5, 7]
]


def calculate_center_point(keypoints, point_indices):
    total_x, total_y, count = 0, 0, 0
    for index in point_indices:
        if keypoints[index][0] > 0 and keypoints[index][1] > 0:
            total_x += keypoints[index][0]
            total_y += keypoints[index][1]
            count += 1
    return (total_x / count, total_y / count) if count > 0 else None


# ==================== 报警声音 ====================
def play_alert_sound():
    components.html("""
    <script>
    (function() {
        var ctx = new (window.AudioContext || window.webkitAudioContext)();
        function beep(freq, start, duration) {
            var osc = ctx.createOscillator();
            var gain = ctx.createGain();
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.frequency.value = freq;
            osc.type = 'square';
            gain.gain.setValueAtTime(0.3, ctx.currentTime + start);
            gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + start + duration);
            osc.start(ctx.currentTime + start);
            osc.stop(ctx.currentTime + start + duration);
        }
        beep(880, 0, 0.3);
        beep(660, 0.35, 0.3);
        beep(880, 0.7, 0.3);
    })();
    </script>
    """, height=0)


def show_fall_alert():
    st.error("⚠️ 警报：检测到跌倒事件！请立即查看！")
    play_alert_sound()


# ==================== 创新点1：置信度加权融合评分 ====================
def compute_fall_score(angle, cy, wy, aspect_ratio, hip_height_ratio, keypoints_conf_row):
    """
    用各关键点的置信度对4个跌倒指标加权求和，得到 0~1 的跌倒概率分数。
    置信度高的关键点对应的指标权重更大，置信度低时降低该指标影响。

    参数：
        angle            : 躯干倾角（度）
        cy, wy           : 胸部/腰部 Y 坐标
        aspect_ratio     : 耳-髋宽高比
        hip_height_ratio : 头髋垂直距离比
        keypoints_conf_row: 单人17个关键点的置信度数组

    返回：
        fall_score (float): 0~1，越大越可能跌倒
    """
    def avg_conf(indices):
        vals = [float(keypoints_conf_row[j]) for j in indices if float(keypoints_conf_row[j]) > 0]
        return float(np.mean(vals)) if vals else 0.0

    # 各指标对应的关键点及其归一化得分
    # 指标1：躯干倾角 —— 使用肩(5,6)和髋(11,12)
    w1 = avg_conf([5, 6, 11, 12])
    s1 = min(angle / 60.0, 1.0)

    # 指标2：胸腰Y坐标 —— 使用肩(5,6)和髋(11,12)
    w2 = avg_conf([5, 6, 11, 12])
    s2 = 1.0 if cy > wy else 0.0

    # 指标3：宽高比 —— 使用耳(3,4)和髋(11,12)
    w3 = avg_conf([3, 4, 11, 12])
    s3 = min(aspect_ratio / 0.6, 1.0)

    # 指标4：头髋垂直距离比 —— 使用鼻(0)和髋(11,12)
    w4 = avg_conf([0, 11, 12])
    s4 = max(0.0, 1.0 - hip_height_ratio / 0.35)

    total_w = w1 + w2 + w3 + w4
    if total_w == 0:
        return 0.0
    return (w1 * s1 + w2 * s2 + w3 * s3 + w4 * s4) / total_w


# ==================== 核心检测函数 ====================
def predict_pose(frame, hip_history=None):
    """
    姿态估计与跌倒检测。

    创新点1：置信度加权融合 —— 用各关键点置信度对4个指标加权评分，
             最终分数 > 0.45 判定跌倒（比简单OR条件更鲁棒）。
    创新点2：时序髋部速度分析 —— 追踪连续帧中髋部Y坐标变化速率，
             快速下降（hip_velocity > 阈值）判定跌倒（仅视频模式有效）。

    参数：
        frame       : BGR图像帧
        hip_history : deque，存储最近帧髋部Y坐标（时序分析用，可为None）

    返回：
        (标注帧, 是否跌倒, 跌倒分数, hip_history)
    """
    results = model(frame)
    fall_detected = False
    fall_score_out = 0.0

    for result in results:
        if result.keypoints is None:
            continue
        try:
            keypoints = result.keypoints.xy.cpu().numpy()
            keypoints_conf = result.keypoints.conf.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().numpy().astype(int) if result.boxes is not None else None

            if boxes is None:
                continue

            for i, person_keypoints in enumerate(keypoints):
                if person_keypoints.size == 0:
                    continue

                left_hip_x,  left_hip_y  = person_keypoints[11]
                right_hip_x, right_hip_y = person_keypoints[12]

                if left_hip_x <= 0 and left_hip_y <= 0 and right_hip_x <= 0 and right_hip_y <= 0:
                    fall = False
                    fall_score = 0.0
                else:
                    # ---------- 指标1：躯干倾角 ----------
                    chest_point = calculate_center_point(person_keypoints, [5, 6])
                    waist_point = calculate_center_point(person_keypoints, [11, 12])
                    if chest_point and waist_point:
                        cx, cy = chest_point
                        wx, wy = waist_point
                        v1 = (0, wy - cy)
                        v2 = (wx - cx, wy - cy)
                        dot = v1[0]*v2[0] + v1[1]*v2[1]
                        norm1 = math.hypot(*v1)
                        norm2 = math.hypot(*v2)
                        angle = math.degrees(math.acos(dot / (norm1 * norm2))) if norm1 > 0 and norm2 > 0 else 0
                    else:
                        angle = 0
                        cy, wy = 0, 0

                    # ---------- 指标2：宽高比 ----------
                    valid_points = [person_keypoints[idx] for idx in [3, 4, 11, 12]
                                    if person_keypoints[idx][0] > 0 and person_keypoints[idx][1] > 0]
                    if valid_points:
                        x_coords = [p[0] for p in valid_points]
                        y_coords = [p[1] for p in valid_points]
                        w_span = max(x_coords) - min(x_coords)
                        h_span = max(y_coords) - min(y_coords)
                        aspect_ratio = w_span / h_span if h_span > 0 else 0
                    else:
                        aspect_ratio = 0

                    # ---------- 指标3：头髋垂直距离比 ----------
                    x1_b, y1_b, x2_b, y2_b = boxes[i]
                    box_h = y2_b - y1_b
                    nose_y = person_keypoints[0][1]
                    if left_hip_y > 0 and right_hip_y > 0:
                        avg_hip_y = (left_hip_y + right_hip_y) / 2
                    else:
                        avg_hip_y = left_hip_y if left_hip_y > 0 else right_hip_y

                    if nose_y > 0 and avg_hip_y > 0 and box_h > 0:
                        hip_height_ratio = abs(avg_hip_y - nose_y) / box_h
                        hip_fallen = hip_height_ratio < 0.35
                    else:
                        hip_height_ratio = 1.0
                        hip_fallen = False

                    # ========== 创新点1：置信度加权融合评分 ==========
                    fall_score = compute_fall_score(
                        angle, cy, wy, aspect_ratio, hip_height_ratio,
                        keypoints_conf[i]
                    )

                    # ========== 创新点2：时序髋部速度分析 ==========
                    temporal_fall = False
                    if hip_history is not None and avg_hip_y > 0:
                        hip_history.append(float(avg_hip_y))
                        if len(hip_history) >= 5:
                            # 计算5帧内髋部Y坐标变化速率（图像Y轴向下，正值=向下移动=跌倒）
                            hip_velocity = (hip_history[-1] - hip_history[-5]) / 5.0
                            # 速率超过检测框高度的1.5%/帧，判定髋部快速下降
                            temporal_fall = hip_velocity > box_h * 0.015

                    # ---------- 综合判断 ----------
                    # 置信度加权分数 > 0.45 OR 时序速度触发
                    fall = fall_score > 0.45 or temporal_fall

                if fall:
                    fall_detected = True
                    fall_score_out = max(fall_score_out, fall_score)

                # 可视化
                x1, y1, x2, y2 = boxes[i]
                color = (0, 0, 255) if fall else (0, 255, 255)
                label = f"Fallen {fall_score:.2f}" if fall else ""
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                for point in person_keypoints:
                    px, py = int(point[0]), int(point[1])
                    if px > 0 and py > 0:
                        cv2.circle(frame, (px, py), 5, (0, 255, 0), -1)

                for connection in skeleton:
                    pa, pb = connection[0] - 1, connection[1] - 1
                    if pa < len(person_keypoints) and pb < len(person_keypoints):
                        if person_keypoints[pa].any() and person_keypoints[pb].any():
                            cv2.line(frame,
                                     (int(person_keypoints[pa][0]), int(person_keypoints[pa][1])),
                                     (int(person_keypoints[pb][0]), int(person_keypoints[pb][1])),
                                     color, 1)
        except Exception:
            continue

    return frame, fall_detected, fall_score_out, hip_history


# ====================  Streamlit 页面逻辑  ====================
if "logged_in" in st.session_state and st.session_state["logged_in"]:
    page = st.session_state.get("page", "首页")
else:
    page = "登录"


def login(username, password):
    return USER_CREDENTIALS.get(username) == password


if page == "登录":
    st.set_page_config(page_title="登录页面", layout="centered")
    st.markdown("<h1 style='text-align: center;'>🔐 登录</h1>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        with st.form("login_form"):
            username = st.text_input("用户名", key="username_input")
            password = st.text_input("密码", type="password", key="password_input")
            submitted = st.form_submit_button("登录")
            if submitted:
                if login(st.session_state["username_input"], st.session_state["password_input"]):
                    st.success(f"欢迎，{st.session_state['username_input']}！登录成功 🎉")
                    st.session_state["logged_in"] = True
                    st.session_state["username"] = st.session_state["username_input"]
                    st.session_state["page"] = "首页"
                    if "rerun" not in st.session_state:
                        st.session_state["rerun"] = True
                        st.rerun()
                else:
                    st.error("用户名或密码错误，请重试。")

if page != "登录":
    menu = st.sidebar.radio("选择操作", ["首页", "图片预估", "视频预估", "摄像头预估"])

    if menu == "首页":
        st.title("欢迎来到姿态预估应用")
        st.write("选择左侧菜单栏进行操作。")

    # -------------------- 图片预估 --------------------
    elif menu == "图片预估":
        st.title("图片预估")
        uploaded_image = st.file_uploader("上传图片", type=["jpg", "jpeg", "png", "webp"])
        if uploaded_image is not None:
            image = np.array(bytearray(uploaded_image.read()), dtype=np.uint8)
            frame = cv2.imdecode(image, cv2.IMREAD_COLOR)
            result_image, fall_detected, fall_score, _ = predict_pose(frame)
            if fall_detected:
                show_fall_alert()
                st.metric("跌倒置信分数", f"{fall_score:.2f}", help="0~1，越高越可能跌倒")
            else:
                st.success("✅ 未检测到跌倒")
            st.image(result_image, channels="BGR", caption="检测结果", use_container_width=True)

    # -------------------- 视频预估 --------------------
    elif menu == "视频预估":
        st.title("视频预估")
        uploaded_video = st.file_uploader("上传视频", type=["mp4", "avi", "mov", "mkv"])
        if uploaded_video is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(uploaded_video.read())
                temp_video_path = tmp.name

            cap = cv2.VideoCapture(temp_video_path)
            if not cap.isOpened():
                st.error("无法读取视频文件，请检查文件格式。")
            else:
                video_container = st.empty()
                alert_container = st.empty()
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                slider_value = st.slider("视频播放进度", 0, frame_count, 0, 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, slider_value)

                # 创新点2：时序分析用的髋部历史队列（视频模式跨帧）
                hip_history = deque(maxlen=10)
                video_fall_triggered = False

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    result_frame, fall_detected, fall_score, hip_history = predict_pose(frame, hip_history)
                    if fall_detected and not video_fall_triggered:
                        with alert_container:
                            st.error("⚠️ 警报：视频中检测到跌倒事件！")
                            play_alert_sound()
                        video_fall_triggered = True
                    frame_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
                    video_container.image(frame_rgb, channels="RGB", use_container_width=True)
                cap.release()

    # -------------------- 摄像头预估 --------------------
    elif menu == "摄像头预估":
        st.title("摄像头预估")
        st.write("使用摄像头拍摄照片进行实时跌倒检测。")

        # 创新点2：摄像头模式下用 session_state 保持跨拍髋部历史
        if "cam_hip_history" not in st.session_state:
            st.session_state["cam_hip_history"] = deque(maxlen=10)

        camera_image = st.camera_input("点击拍摄")
        if camera_image is not None:
            image = np.array(bytearray(camera_image.read()), dtype=np.uint8)
            frame = cv2.imdecode(image, cv2.IMREAD_COLOR)
            result_image, fall_detected, fall_score, updated_history = predict_pose(
                frame, st.session_state["cam_hip_history"]
            )
            st.session_state["cam_hip_history"] = updated_history

            if fall_detected:
                show_fall_alert()
                st.metric("跌倒置信分数", f"{fall_score:.2f}", help="0~1，越高越可能跌倒")
            else:
                st.success("✅ 未检测到跌倒")
            st.image(result_image, channels="BGR", caption="检测结果", use_container_width=True)
