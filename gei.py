# -*- coding: utf-8 -*-

import cv2
import math
import time
import datetime
import os
import numpy as np
from collections import deque
from ultralytics import YOLO


# ===================== 配置參數 =====================
class Config:
    """統一管理所有配置參數"""
    # GEI參數
    GEI_SIZE = (64, 128)  # (width, height)
    MIN_FRAMES_FOR_GEI = 15  # 至少需要15幀才生成GEI
    MAX_FRAMES_BUFFER = 30   # 最多保留30幀
    MAX_GEI_FEATURES = 20    # 最多保留20個 GEI 特徵
    
    # 門線檢測參數
    GATE_ACTIVATION_DISTANCE = 150  # 開始收集特徵的距離（像素）
    GATE_TRIGGER_DISTANCE = 30      # 觸發跨越事件的距離（像素）
    MIN_NORMAL_MOVEMENT = 2         # 最小法向位移（像素）
    EVENT_COOLDOWN = 1.0            # 事件冷卻時間（秒）
    
    # Person匹配參數
    SIMILARITY_THRESHOLD = 0.55     # GEI相似度閾值
    SHORT_DISAPPEAR_TIMEOUT = 30.0  # Track短暫消失的時限
    
    # 檔案儲存
    SAVE_DIR = "gei_output"
    SAVE_GEI_IMAGES = True          # 【DEBUG】是否儲存 GEI 圖像
    SAVE_DEBUG_INFO = True          # 【DEBUG】是否儲存除錯資訊


# ===================== 輔助函數 =====================
def point_to_line_distance(point, line_start, line_end):
    """計算點到線段的最短距離"""
    px, py = point
    ax, ay = line_start
    bx, by = line_end
    
    line_vec = (bx - ax, by - ay)
    point_vec = (px - ax, py - ay)
    
    line_len_sq = line_vec[0]**2 + line_vec[1]**2
    if line_len_sq == 0:
        return math.hypot(px - ax, py - ay)
    
    t = max(0, min(1, (point_vec[0]*line_vec[0] + point_vec[1]*line_vec[1]) / line_len_sq))
    
    proj_x = ax + t * line_vec[0]
    proj_y = ay + t * line_vec[1]
    
    return math.hypot(px - proj_x, py - proj_y)


def calculate_side_sign(line_start, line_end, point):
    """計算點相對於線段的方向: +1(右側/B側), -1(左側/A側), 0(線上)"""
    (x1, y1), (x2, y2) = line_start, line_end
    px, py = point
    
    cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
    
    if cross > 0:
        return 1
    elif cross < 0:
        return -1
    else:
        return 0


def is_inside_zone(side_sign, gate_in_direction):
    """判斷是否在「內側」區域"""
    return (side_sign > 0 and gate_in_direction in (1, "A", "a")) or \
           (side_sign < 0 and gate_in_direction in (-1, "B", "b"))


def cosine_similarity(vec1, vec2):
    """計算兩個向量的餘弦相似度"""
    if vec1 is None or vec2 is None:
        return 0.0
    dot = np.dot(vec1, vec2)
    norm = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    return float(dot / (norm + 1e-8))

def _time_str():
    """返回時間字串用於檔案命名"""
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")

# ===================== GEI處理類別 =====================
class GEIProcessor:
    """GEI處理器 - 負責silhouette收集和GEI生成"""
    
    def __init__(self, config):
        self.config = config
    
    def extract_silhouette(self, frame, bbox):
        
        x1, y1, x2, y2 = bbox
        h_orig, w_orig = frame.shape[:2]
        
        # 1. 裁剪和灰度化
        pad = 5
        x1p = max(0, x1 - pad); y1p = max(0, y1 - pad)
        x2p = min(w_orig, x2 + pad); y2p = min(h_orig, y2 + pad)
        crop = frame[y1p:y2p, x1p:x2p]
        
        if crop.size == 0:
            return None
        
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        
        # 2. 輪廓提取
        FIXED_THRESHOLD = 100 
        _, binary = cv2.threshold(gray, FIXED_THRESHOLD, 255, cv2.THRESH_BINARY)
        
        # 尋找最大輪廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        
        largest_contour = max(contours, key=cv2.contourArea)
        
        # 建立只包含人物輪廓的圖像
        silhouette_only = np.zeros_like(binary)
        cv2.drawContours(silhouette_only, [largest_contour], -1, 255, cv2.FILLED)
        
        # 找到人物的實際邊界框
        bx, by, bw, bh = cv2.boundingRect(largest_contour)
        sil_crop = silhouette_only[by:by+bh, bx:bx+bw]
        
        if sil_crop.shape[0] <= 0 or sil_crop.shape[1] <= 0:
            return None
            
        # 3. 尺寸正規化 (Size Normalization)
        # GEI_SIZE = (W, H) = (64, 128)
        target_h = self.config.GEI_SIZE[1] 
        scale = target_h / sil_crop.shape[0]
        resized_w = int(sil_crop.shape[1] * scale)
        sil_resized = cv2.resize(sil_crop, (resized_w, target_h), interpolation=cv2.INTER_AREA)

        # 4. 水平對齊 (Horizontal Alignment)
        half_h = target_h // 2
        upper_sil = sil_resized[:half_h, :]
        
        M = cv2.moments(upper_sil)
        if M["m00"] == 0:
            cx = sil_resized.shape[1] // 2
        else:
            cx = int(M["m10"] / M["m00"])

        target_center_x = self.config.GEI_SIZE[0] // 2 
        shift_x = target_center_x - cx

        # 5. 貼入最終 GEI 尺寸的圖像
        # 【修正點】：將 GEI_SIZE (W, H) 轉換為 NumPy 圖像形狀 (H, W)
        target_shape_H_W = (self.config.GEI_SIZE[1], self.config.GEI_SIZE[0])
        final_sil = np.zeros(target_shape_H_W, dtype=np.uint8) 
        
        # 計算貼上的座標，處理邊界溢出
        start_x = max(0, shift_x)
        end_x = min(self.config.GEI_SIZE[0], shift_x + sil_resized.shape[1])
        
        start_src = max(0, -shift_x)
        end_src = min(sil_resized.shape[1], self.config.GEI_SIZE[0] - shift_x)
        
        # 貼上輪廓 (現在兩邊的高度都是 target_h=128，不會廣播錯誤)
        final_sil[:, start_x:end_x] = sil_resized[:, start_src:end_src]
        
        # 6. 歸一化到 [0, 1]
        return final_sil.astype(np.float32) / 255.0
    
    def generate_gei(self, silhouette_buffer):
        """生成GEI特徵向量"""
        if len(silhouette_buffer) < self.config.MIN_FRAMES_FOR_GEI:
            return None
        
        silhouettes = np.stack(list(silhouette_buffer), axis=0)  # (N, H, W)
        gei_image = np.mean(silhouettes, axis=0)  # (H, W)
        gei_vector = gei_image.flatten()
        
        norm = np.linalg.norm(gei_vector)
        if norm < 1e-8:
            return None
        
        return gei_vector / norm


# ===================== Person管理類別 =====================
class PersonRecord:
    """個人記錄 - 儲存一個人的所有資訊"""
    
    def __init__(self, person_id, first_seen_time):
        self.person_id = person_id
        self.first_seen = first_seen_time
        self.last_seen = first_seen_time
        
        self.entry_time = None
        self.exit_time = None
        self.is_inside = False
        
        self.track_ids = set()
        self.gei_features = []
        self.last_position = None
    
    def add_gei_feature(self, gei_vector):
        """新增GEI特徵"""
        if gei_vector is None:
            return
        
        self.gei_features.append(gei_vector)
        
        if len(self.gei_features) > 20:
            self.gei_features.pop(0)
    
    def get_average_gei(self):
        """取得平均GEI特徵"""
        if not self.gei_features:
            return None
        return np.mean(self.gei_features, axis=0)
    
    def update_last_seen(self, timestamp, position):
        """更新最後出現時間和位置"""
        self.last_seen = timestamp
        self.last_position = position


class PersonManager:
    """Person管理器 - 統一管理所有Person的建立、匹配、更新"""
    
    def __init__(self, config):
        self.config = config
        self.persons = {}  # person_id -> PersonRecord
        self.next_person_id = 1
        
        self.track_to_person = {}  # track_id -> person_id
        self.disappeared_tracks = {}  # track_id -> (disappear_time, person_id)
    
    def find_matching_person(self, gei_vector, current_position, current_time, track_id=None):
        """
        尋找匹配的Person
        返回: best_person, best_similarity
        """
        if gei_vector is None:
            return None, 0.0
        
        best_person = None
        best_similarity = 0.0
        debug_scores = []
        
        for person in self.persons.values():
            if len(person.gei_features) < 1:
                continue
            
            avg_gei = person.get_average_gei()
            similarity = cosine_similarity(gei_vector, avg_gei)
            
            # --- 簡化且弱化的時空衰減因子 (保持原樣，但影響較小) ---
            time_gap = current_time - person.last_seen
            if time_gap > self.config.SHORT_DISAPPEAR_TIMEOUT:
                similarity *= 0.9  
            
            if person.last_position and current_position:
                distance = math.hypot(
                    current_position[0] - person.last_position[0],
                    current_position[1] - person.last_position[1]
                )
                if distance > 200:
                    similarity *= 0.8
            # ----------------------------------------------------

            debug_scores.append((person.person_id, similarity))
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_person = person
        
        # 【DEBUG輸出】
        if self.config.SAVE_DEBUG_INFO and track_id is not None and len(debug_scores) > 0:
            # 找到最高匹配對象的ID
            highest_match_pid = max(debug_scores, key=lambda x: x[1])[0]
            
            if best_similarity < self.config.SIMILARITY_THRESHOLD:
                print(f"[DEBUG: GEI Low] T{track_id} 最高匹配 P{highest_match_pid}，分數: {best_similarity:.3f} (低於 {self.config.SIMILARITY_THRESHOLD})")
            else:
                 print(f"[DEBUG: GEI High] T{track_id} 成功匹配 P{highest_match_pid}，分數: {best_similarity:.3f}")
        
        # 檢查是否超過閾值
        if best_similarity >= self.config.SIMILARITY_THRESHOLD:
            return best_person, best_similarity
        
        return None, 0.0
    
    def create_new_person(self, current_time):
        """建立新Person"""
        person_id = self.next_person_id
        self.next_person_id += 1
        
        person = PersonRecord(person_id, current_time)
        self.persons[person_id] = person
        
        print(f"[NEW PERSON] 建立新Person ID: {person_id}")
        return person
    
    def link_track_to_person(self, track_id, person, gei_vector, position, current_time):
        """將Track連結到Person"""
        self.track_to_person[track_id] = person.person_id
        
        if track_id not in person.track_ids:
            person.track_ids.add(track_id)
            print(f"[LINK] Track {track_id} -> Person {person.person_id}")
        
        person.add_gei_feature(gei_vector)
        person.update_last_seen(current_time, position)
        
        if track_id in self.disappeared_tracks:
            del self.disappeared_tracks[track_id]
    
    def mark_track_disappeared(self, track_id, current_time):
        """標記Track消失"""
        if track_id in self.track_to_person:
            person_id = self.track_to_person[track_id]
            self.disappeared_tracks[track_id] = (current_time, person_id)
            
            if person_id in self.persons:
                print(f"[DISAPPEAR] Track {track_id} 暫時消失 (Person {person_id})")

# ===================== 主追蹤器 =====================
class GaitTracker:
    """步態追蹤器主類別"""
    
    def __init__(self, video_path, gates, config=None):
        self.video_path = video_path
        self.gates = gates
        self.config = config or Config()
        
        self.gei_processor = GEIProcessor(self.config)
        self.person_manager = PersonManager(self.config)
        
        self.track_silhouette_buffer = {}
        self.track_activated = {}
        self.track_last_position = {}
        
        self.gate_runtime = {}
        self.last_event_time = {}
        
        self.active_tracks = set()
        
        os.makedirs(self.config.SAVE_DIR, exist_ok=True)
    
    def process_video(self):
        """處理影片的主循環"""
        cap = cv2.VideoCapture(self.video_path)
        model = YOLO("yolov8n.pt")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            current_time = time.time()
            
            # Step 1: YOLO偵測和追蹤
            results = model.track(frame, persist=True, conf=0.3, classes=[0], verbose=False)
            current_tracks = set()
            
            if results and results[0].boxes is not None:
                for box in results[0].boxes:
                    if box.id is None:
                        continue
                    
                    track_id = int(box.id.item())
                    current_tracks.add(track_id)
                    
                    bbox = tuple(map(int, box.xyxy[0].tolist()))
                    x1, y1, x2, y2 = bbox
                    foot_position = (int((x1 + x2) / 2), y2)
                    
                    # 視覺化
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.circle(frame, foot_position, 5, (0, 0, 255), -1)
                    
                    # Step 2: 檢查是否接近門線（激活特徵收集）
                    near_gate = self._check_gate_proximity(foot_position)
                    
                    if near_gate and track_id not in self.track_activated:
                        self.track_activated[track_id] = True
                        print(f"[ACTIVATE] Track {track_id} 接近門線，開始收集GEI特徵")
                    
                    # Step 3: 收集silhouette
                    gei_vector = None
                    if track_id in self.track_activated:
                        silhouette = self.gei_processor.extract_silhouette(frame, bbox)
                        
                        if silhouette is not None:
                            if track_id not in self.track_silhouette_buffer:
                                self.track_silhouette_buffer[track_id] = deque(
                                    maxlen=self.config.MAX_FRAMES_BUFFER
                                )
                            self.track_silhouette_buffer[track_id].append(silhouette)
                            
                            buffer = self.track_silhouette_buffer[track_id]
                            gei_vector = self.gei_processor.generate_gei(buffer)
                            
                            # 【DEBUG】如果 GEI 生成成功，儲存 GEI 圖像
                            if gei_vector is not None and self.config.SAVE_GEI_IMAGES:
                                gei_image = (gei_vector.reshape(self.config.GEI_SIZE[1], self.config.GEI_SIZE[0]) * 255).astype(np.uint8)
                                filename = os.path.join(self.config.SAVE_DIR, f"{_time_str()}_T{track_id}_GEI.png")
                                cv2.imwrite(filename, gei_image)
                            
                            # 顯示收集進度
                            progress = f"GEI: {len(buffer)}/{self.config.MIN_FRAMES_FOR_GEI}"
                            color = (0, 255, 0) if gei_vector is not None else (0, 165, 255)
                            cv2.putText(frame, progress, (x1, y1 - 10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    # Step 4: Person識別和連結
                    person = self._identify_person(
                        track_id, gei_vector, foot_position, current_time
                    )
                    
                    # 顯示Person ID
                    if person:
                        label = f"P{person.person_id} (T{track_id})"
                        cv2.putText(frame, label, (x1, y1 - 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    # Step 5: 門線跨越檢測
                    self._detect_gate_crossing(
                        track_id, person, foot_position, current_time, frame, bbox
                    )
                    
                    # 更新位置記錄
                    self.track_last_position[track_id] = foot_position
            
            # Step 6: 處理消失的Track
            disappeared = self.active_tracks - current_tracks
            for track_id in disappeared:
                self.person_manager.mark_track_disappeared(track_id, current_time)
            
            self.active_tracks = current_tracks
            
            # Step 7: 定期清理
            # if frame_count % 300 == 0:
            #     self.person_manager.cleanup_old_records(current_time)
            
            # Step 8: 繪製門線和統計
            self._draw_gates(frame, current_time)
            self._draw_statistics(frame)
            
            cv2.imshow("Gait Recognition", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        self._print_final_report()
    
    def _check_gate_proximity(self, position):
        """檢查是否接近任何門線"""
        for gate in self.gates:
            dist = point_to_line_distance(position, gate["a"], gate["b"])
            if dist <= self.config.GATE_ACTIVATION_DISTANCE:
                return True
        return False
    
    def _identify_person(self, track_id, gei_vector, position, current_time):
        
        # 1. Case 1: Track ID 直接連結
        if track_id in self.person_manager.track_to_person:
            person_id = self.person_manager.track_to_person[track_id]
            person = self.person_manager.persons[person_id]
            
            person.add_gei_feature(gei_vector)
            person.update_last_seen(current_time, position)
            
            return person
        
        # 2. Case 2: GEI 特徵匹配
        if gei_vector is not None:
            # 傳遞 track_id 僅用於 debug 輸出
            person, similarity = self.person_manager.find_matching_person(
                gei_vector, position, current_time, track_id=track_id 
            )
            
            if person:
                # 匹配成功，連結 Track ID
                print(f"[MATCH] Track {track_id} 匹配到 Person {person.person_id} "
                      f"(GEI相似度: {similarity:.3f})")
                self.person_manager.link_track_to_person(
                    track_id, person, gei_vector, position, current_time
                )
                return person
        
        # 3. Case 3: 建立新 Person
        person = self.person_manager.create_new_person(current_time)
        self.person_manager.link_track_to_person(
            track_id, person, gei_vector, position, current_time
        )
        
        return person
    
    def _detect_gate_crossing(self, track_id, person, position, current_time, frame, bbox):
        """檢測門線跨越事件"""
        if not person:
            return
        
        for gate in self.gates:
            gate_id = gate["id"]
            
            if gate_id not in self.gate_runtime:
                self.gate_runtime[gate_id] = {"last_side": {}, "flash_until": 0}
            
            rt = self.gate_runtime[gate_id]
            
            current_side = calculate_side_sign(gate["a"], gate["b"], position)
            previous_side = rt["last_side"].get(track_id, 0)
            distance = point_to_line_distance(position, gate["a"], gate["b"])
            
            if distance > self.config.GATE_TRIGGER_DISTANCE:
                rt["last_side"][track_id] = current_side
                continue
            
            if previous_side != 0 and current_side != 0 and previous_side != current_side:
                cross_direction = "A->B" if (previous_side < 0 and current_side > 0) else "B->A"
                inside_before = is_inside_zone(previous_side, gate.get("in_direction", 1))
                inside_after = is_inside_zone(current_side, gate.get("in_direction", 1))
                
                if not inside_before and inside_after:
                    event_type = "Entry"
                elif inside_before and not inside_after:
                    event_type = "Exit"
                else:
                    event_type = "Pass"
                
                key = (gate_id, person.person_id)
                if current_time - self.last_event_time.get(key, 0) < self.config.EVENT_COOLDOWN:
                    rt["last_side"][track_id] = current_side
                    continue
                
                self.last_event_time[key] = current_time
                
                if event_type == "Entry":
                    person.entry_time = current_time
                    person.is_inside = True
                elif event_type == "Exit":
                    person.exit_time = current_time
                    person.is_inside = False
                
                print(f"[EVENT] Person {person.person_id} {event_type} at {gate['name']} "
                      f"(direction: {cross_direction})")
                
                color = (0, 255, 0) if event_type == "Entry" else (0, 0, 255)
                x1, y1, x2, y2 = bbox
                cv2.putText(frame, f"{event_type}!", (x1, y2 + 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
                rt["flash_until"] = current_time + 0.5
            
            rt["last_side"][track_id] = current_side
    
    def _draw_gates(self, frame, current_time):
        """繪製門線"""
        for gate in self.gates:
            gate_id = gate["id"]
            rt = self.gate_runtime.get(gate_id, {})
            
            if current_time < rt.get("flash_until", 0):
                color = (0, 255, 255)
            else:
                color = (255, 255, 255)
            
            cv2.line(frame, gate["a"], gate["b"], color, 3)
            cv2.putText(frame, gate["name"], 
                       (gate["a"][0] + 10, gate["a"][1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    def _draw_statistics(self, frame):
        """繪製統計資訊"""
        info = [
            f"Active Tracks: {len(self.active_tracks)}",
            f"Total Persons: {len(self.person_manager.persons)}",
            f"Inside: {sum(1 for p in self.person_manager.persons.values() if p.is_inside)}"
        ]
        
        y = 30
        for text in info:
            cv2.putText(frame, text, (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y += 30
    
    def _print_final_report(self):
        """列印最終報告"""
        print("\n" + "="*60)
        print("最終統計報告")
        print("="*60)
        print(f"總共識別人數: {len(self.person_manager.persons)}")
        
        for person in self.person_manager.persons.values():
            print(f"\nPerson {person.person_id}:")
            print(f"  對應Track IDs: {list(person.track_ids)}")
            print(f"  GEI特徵數量: {len(person.gei_features)}")
            print(f"  狀態: {'內側' if person.is_inside else '外側'}")
            if person.entry_time:
                entry = datetime.datetime.fromtimestamp(person.entry_time).strftime('%H:%M:%S')
                print(f"  進入時間: {entry}")
            if person.exit_time:
                exit_time = datetime.datetime.fromtimestamp(person.exit_time).strftime('%H:%M:%S')
                print(f"  離開時間: {exit_time}")


# ===================== 門線設置 =====================
def setup_gates_interactive(frame):
    """互動式設置門線"""
    gates = []
    temp_points = []
    
    clone = frame.copy()
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal temp_points
        
        if event == cv2.EVENT_LBUTTONDOWN:
            temp_points.append((x, y))
            
            if len(temp_points) == 2:
                gate = {
                    "id": len(gates),
                    "name": f"Gate{len(gates) + 1}",
                    "a": temp_points[0],
                    "b": temp_points[1],
                    "in_direction": 1  # 預設右側為內側
                }
                gates.append(gate)
                temp_points = []
                print(f"建立門線: {gate['name']}")
    
    cv2.namedWindow("Setup Gates")
    cv2.setMouseCallback("Setup Gates", mouse_callback)
    
    print("\n門線設置說明:")
    print("- 點擊兩次建立一條門線")
    print("- 按 Enter 完成設置")
    print("- 按 ESC 取消\n")
    
    while True:
        display = clone.copy()
        
        for gate in gates:
            cv2.line(display, gate["a"], gate["b"], (0, 255, 0), 3)
            cv2.circle(display, gate["a"], 5, (255, 0, 0), -1)
            cv2.circle(display, gate["b"], 5, (0, 0, 255), -1)
            cv2.putText(display, gate["name"], 
                       (gate["a"][0] + 10, gate["a"][1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        for pt in temp_points:
            cv2.circle(display, pt, 5, (0, 255, 255), -1)
        
        cv2.putText(display, "Click 2 points to create a gate | Enter: Done | ESC: Cancel",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow("Setup Gates", display)
        
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            cv2.destroyWindow("Setup Gates")
            return []
        elif key == 13:
            cv2.destroyWindow("Setup Gates")
            return gates
    
    return gates


# ===================== 主程式 =====================
def main():
    """主程式入口"""
    
    # 設定影片路徑
    video_path = "test.mp4"
    
    if not os.path.exists(video_path):
        print(f"找不到影片: {video_path}")
        return
    
    cap = cv2.VideoCapture(video_path)
    ret, first_frame = cap.read()
    cap.release()
    
    if not ret:
        print("無法讀取影片")
        return
    
    print("正在設置門線...")
    gates = setup_gates_interactive(first_frame)
    
    if not gates:
        print("未設置門線，結束程式")
        return
    
    print(f"\n已設置 {len(gates)} 條門線")
    for gate in gates:
        print(f"  {gate['name']}: A{gate['a']} -> B{gate['b']}")
    
    config = Config()
    
    print("\n開始處理影片...")
    tracker = GaitTracker(video_path, gates, config)
    tracker.process_video()
    
    print("\n處理完成!")


if __name__ == "__main__":
    main()