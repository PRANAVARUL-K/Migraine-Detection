import cv2
import mediapipe as mp
import numpy as np
import time
import math
from collections import deque
import tkinter as tk
from tkinter import messagebox
import threading

class MigraineLiveDetector:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize hand detection
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Facial landmarks for key features
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.EYEBROWS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 124, 35, 31, 228, 229, 230, 231, 232, 233, 244, 245, 122, 6, 202, 214, 234]
        self.MOUTH = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
        
        # Tracking variables
        self.blink_counter = 0
        self.blink_threshold = 0.25
        self.blink_history = deque(maxlen=30)  # Last 30 frames (1 second at 30 FPS)
        
        self.squint_history = deque(maxlen=30)
        self.frown_history = deque(maxlen=30)
        self.head_tilt_history = deque(maxlen=30)
        self.eye_rubbing_history = deque(maxlen=30)
        self.temple_touch_history = deque(maxlen=30)
        self.mouth_tension_history = deque(maxlen=30)
        self.eye_pressure_history = deque(maxlen=30)
        self.neck_strain_history = deque(maxlen=30)
        self.rapid_movement_history = deque(maxlen=60)  # Longer window for movement patterns
        
        # Advanced tracking
        self.previous_landmarks = None
        self.movement_threshold = 0.01
        self.pupil_constriction_history = deque(maxlen=30)
        self.asymmetry_history = deque(maxlen=30)
        self.fatigue_indicators = deque(maxlen=60)
        
        # Distress indicators
        self.distress_score = 0
        self.distress_threshold = 6  # Lowered threshold for easier triggering
        self.last_question_time = 0
        self.question_cooldown = 30  # 30 seconds between question sessions
        
        # Questions for migraine assessment
        self.migraine_questions = [
            "Are you experiencing head pain or pressure?",
            "Is light bothering your eyes right now?",
            "Do you feel nauseous or dizzy?",
            "Are you having trouble concentrating?",
            "Would you like to find a safe place to pull over?"
        ]
        
        self.current_answers = []
        self.assessment_active = False
        
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def get_eye_aspect_ratio(self, eye_landmarks, landmarks):
        """Calculate Eye Aspect Ratio (EAR) for blink detection"""
        # Vertical eye landmarks
        A = self.calculate_distance(landmarks[eye_landmarks[1]], landmarks[eye_landmarks[5]])
        B = self.calculate_distance(landmarks[eye_landmarks[2]], landmarks[eye_landmarks[4]])
        # Horizontal eye landmark
        C = self.calculate_distance(landmarks[eye_landmarks[0]], landmarks[eye_landmarks[3]])
        
        # EAR formula
        ear = (A + B) / (2.0 * C)
        return ear
    
    def detect_squinting(self, landmarks):
        """Detect squinting by measuring eye openness"""
        left_ear = self.get_eye_aspect_ratio([362, 385, 387, 263, 373, 380], landmarks)
        right_ear = self.get_eye_aspect_ratio([33, 160, 158, 133, 153, 144], landmarks)
        
        avg_ear = (left_ear + right_ear) / 2.0
        squinting = avg_ear < 0.2  # Threshold for squinting
        
        self.squint_history.append(squinting)
        return squinting
    
    def detect_frowning(self, landmarks):
        """Detect frowning by analyzing eyebrow position"""
        # Get eyebrow points
        left_brow = np.mean([landmarks[70], landmarks[63], landmarks[105]], axis=0)
        right_brow = np.mean([landmarks[299], landmarks[293], landmarks[334]], axis=0)
        
        # Get eye center points
        left_eye_center = np.mean([landmarks[159], landmarks[145]], axis=0)
        right_eye_center = np.mean([landmarks[386], landmarks[374]], axis=0)
        
        # Calculate brow-eye distance (lower values indicate frowning)
        left_distance = abs(left_brow[1] - left_eye_center[1])
        right_distance = abs(right_brow[1] - right_eye_center[1])
        
        avg_distance = (left_distance + right_distance) / 2.0
        frowning = avg_distance < 0.02  # Threshold for frowning
        
        self.frown_history.append(frowning)
        return frowning
    
    def detect_eye_rubbing_gesture(self, landmarks, hand_landmarks=None):
        """Enhanced detection for eye rubbing using hand tracking with proper coordinate matching"""
        if hand_landmarks is None:
            self.eye_rubbing_history.append(False)
            return False
        
        # Get eye centers in NORMALIZED coordinates (same as hand landmarks)
        h, w = 480, 640  # We'll get actual dimensions from frame
        
        # Convert face landmarks from pixel to normalized coordinates
        left_eye_center_norm = [landmarks[159][0] / w, landmarks[159][1] / h]
        right_eye_center_norm = [landmarks[386][0] / w, landmarks[386][1] / h]
        
        # Define eye regions with larger detection zones
        eye_detection_radius = 0.08  # Increased radius for easier detection
        
        eye_rubbing_detected = False
        
        for hand in hand_landmarks:
            # Get fingertip positions (already in normalized coordinates)
            fingertips = [
                [hand.landmark[4].x, hand.landmark[4].y],   # Thumb tip
                [hand.landmark[8].x, hand.landmark[8].y],   # Index finger tip
                [hand.landmark[12].x, hand.landmark[12].y], # Middle finger tip
                [hand.landmark[16].x, hand.landmark[16].y], # Ring finger tip
                [hand.landmark[20].x, hand.landmark[20].y], # Pinky tip
            ]
            
            for fingertip in fingertips:
                # Calculate distances to both eyes
                left_eye_distance = math.sqrt(
                    (fingertip[0] - left_eye_center_norm[0])**2 + 
                    (fingertip[1] - left_eye_center_norm[1])**2
                )
                right_eye_distance = math.sqrt(
                    (fingertip[0] - right_eye_center_norm[0])**2 + 
                    (fingertip[1] - right_eye_center_norm[1])**2
                )
                
                # Check if any fingertip is close to either eye
                if left_eye_distance < eye_detection_radius or right_eye_distance < eye_detection_radius:
                    eye_rubbing_detected = True
                    break
            
            if eye_rubbing_detected:
                break
        
        self.eye_rubbing_history.append(eye_rubbing_detected)
        return eye_rubbing_detected
    
    def detect_temple_massage_gesture(self, landmarks, hand_landmarks=None):
        """Detect temple massage/rubbing/pressure gestures using proper coordinate matching"""
        if hand_landmarks is None:
            self.temple_touch_history.append(False)
            return False
        
        # Get frame dimensions for coordinate conversion
        h, w = 480, 640  # We'll use actual frame dimensions
        
        # Convert temple landmarks to normalized coordinates
        # Temple regions are approximately at forehead sides
        left_temple_norm = [(landmarks[67][0] / w) - 0.06, landmarks[67][1] / h]  # Offset left
        right_temple_norm = [(landmarks[297][0] / w) + 0.06, landmarks[297][1] / h]  # Offset right
        
        # Larger detection radius for easier temple detection
        temple_detection_radius = 0.10
        
        temple_massage_detected = False
        
        for hand in hand_landmarks:
            # Check all fingertips and palm area
            hand_points = [
                [hand.landmark[4].x, hand.landmark[4].y],   # Thumb tip
                [hand.landmark[8].x, hand.landmark[8].y],   # Index finger tip
                [hand.landmark[12].x, hand.landmark[12].y], # Middle finger tip
                [hand.landmark[16].x, hand.landmark[16].y], # Ring finger tip
                [hand.landmark[20].x, hand.landmark[20].y], # Pinky tip
                [hand.landmark[0].x, hand.landmark[0].y],   # Wrist
                [hand.landmark[9].x, hand.landmark[9].y],   # Middle finger MCP (palm area)
            ]
            
            for hand_point in hand_points:
                # Calculate distances to both temple regions
                left_temple_distance = math.sqrt(
                    (hand_point[0] - left_temple_norm[0])**2 + 
                    (hand_point[1] - left_temple_norm[1])**2
                )
                right_temple_distance = math.sqrt(
                    (hand_point[0] - right_temple_norm[0])**2 + 
                    (hand_point[1] - right_temple_norm[1])**2
                )
                
                # Check if any hand part is close to temple areas
                if left_temple_distance < temple_detection_radius or right_temple_distance < temple_detection_radius:
                    temple_massage_detected = True
                    break
            
            if temple_massage_detected:
                break
        
        self.temple_touch_history.append(temple_massage_detected)
        return temple_massage_detected
    
    def detect_mouth_tension(self, landmarks):
        """Detect jaw clenching or mouth tension - independent of mouth open/closed"""
        # Focus on jaw muscle tension rather than mouth opening
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        upper_lip = landmarks[13]
        lower_lip = landmarks[14]
        
        # Get jaw corner points for tension analysis
        left_jaw = landmarks[172]
        right_jaw = landmarks[397]
        
        # Calculate jaw width vs mouth width ratio
        jaw_width = self.calculate_distance(left_jaw, right_jaw)
        mouth_width = self.calculate_distance(left_mouth, right_mouth)
        
        if mouth_width > 0 and jaw_width > 0:
            # Tension ratio - when jaw is clenched, this ratio changes
            tension_ratio = mouth_width / jaw_width
            
            # Also check for lip compression regardless of mouth opening
            lip_compression = self.calculate_distance(upper_lip, lower_lip)
            
            # Detect tension through muscle tightness patterns
            jaw_tensed = (tension_ratio < 0.7 and lip_compression < 0.01)  # Very tight lips and narrow mouth relative to jaw
        else:
            jaw_tensed = False
        
        self.mouth_tension_history.append(jaw_tensed)
        return jaw_tensed
    
    def detect_eye_pressure_signs(self, landmarks):
        """Detect signs of eye pressure or strain"""
        # Upper and lower eyelid distances
        left_upper = landmarks[159]
        left_lower = landmarks[145]
        right_upper = landmarks[386]
        right_lower = landmarks[374]
        
        left_eye_pressure = self.calculate_distance(left_upper, left_lower)
        right_eye_pressure = self.calculate_distance(right_upper, right_lower)
        
        # Very small distances indicate pressure/strain
        pressure_detected = (left_eye_pressure < 0.008 or right_eye_pressure < 0.008)
        self.eye_pressure_history.append(pressure_detected)
        
        return pressure_detected
    
    def detect_neck_strain(self, landmarks):
        """Detect neck strain through head positioning patterns - fixed calculation"""
        # Use a simpler and more reliable approach
        # Compare the relative positions of key facial points
        
        nose_tip = landmarks[1]
        left_cheek = landmarks[116]  
        right_cheek = landmarks[345]
        chin = landmarks[175]
        forehead = landmarks[9]
        
        # Calculate head tilt using cheek-to-cheek line (more reliable than ear approximation)
        cheek_vector = np.array([right_cheek[0] - left_cheek[0], right_cheek[1] - left_cheek[1]])
        
        # Calculate angle from horizontal (0 degrees = perfectly horizontal)
        tilt_angle = abs(math.degrees(math.atan2(cheek_vector[1], cheek_vector[0])))
        
        # Calculate forward/backward head posture using nose-chin relationship
        face_height = abs(forehead[1] - chin[1])
        nose_offset = abs(nose_tip[0] - ((left_cheek[0] + right_cheek[0]) / 2))
        
        if face_height > 0:
            forward_ratio = nose_offset / face_height
        else:
            forward_ratio = 0
        
        # Detect strain with more conservative thresholds
        significant_tilt = tilt_angle > 20  # Head tilted more than 20 degrees
        significant_forward_lean = forward_ratio > 0.15  # Significant forward/backward lean
        
        neck_strained = significant_tilt or significant_forward_lean
        
        self.neck_strain_history.append(neck_strained)
        
        # Debug information (you can remove this later)
        if hasattr(self, 'debug_counter'):
            self.debug_counter += 1
        else:
            self.debug_counter = 1
            
        if self.debug_counter % 30 == 0:  # Print debug info every 30 frames (1 second)
            print(f"Debug - Tilt: {tilt_angle:.1f}°, Forward ratio: {forward_ratio:.3f}, Strained: {neck_strained}")
        
        return neck_strained
    
    def detect_rapid_eye_movements(self, landmarks):
        """Detect rapid or erratic eye movements - with movement smoothing"""
        if self.previous_landmarks is None:
            return False
        
        # Track eye center movements with smoothing
        left_eye_center = np.mean([landmarks[159], landmarks[145]], axis=0)
        right_eye_center = np.mean([landmarks[386], landmarks[374]], axis=0)
        
        if hasattr(self, 'prev_left_eye') and hasattr(self, 'prev_right_eye'):
            left_movement = self.calculate_distance(left_eye_center, self.prev_left_eye)
            right_movement = self.calculate_distance(right_eye_center, self.prev_right_eye)
            
            # Add movement smoothing to reduce false positives from normal micro-movements
            if not hasattr(self, 'movement_buffer'):
                self.movement_buffer = deque(maxlen=5)  # Buffer last 5 movements
            
            current_movement = max(left_movement, right_movement)
            self.movement_buffer.append(current_movement)
            
            # Only detect rapid movement if it's consistently high across multiple frames
            avg_movement = np.mean(list(self.movement_buffer))
            rapid_movement = (current_movement > 0.02) and (avg_movement > 0.01)
            
            self.rapid_movement_history.append(rapid_movement)
            
            self.prev_left_eye = left_eye_center
            self.prev_right_eye = right_eye_center
            return rapid_movement
        
        self.prev_left_eye = left_eye_center
        self.prev_right_eye = right_eye_center
        return False
    
    def detect_facial_asymmetry(self, landmarks):
        """Detect facial asymmetry that might indicate neurological stress"""
        # Compare left and right sides of face
        left_cheek = landmarks[116]
        right_cheek = landmarks[345]
        nose_center = landmarks[1]
        
        left_distance = abs(left_cheek[0] - nose_center[0])
        right_distance = abs(right_cheek[0] - nose_center[0])
        
        # Avoid division by zero and make more restrictive
        if max(left_distance, right_distance) == 0:
            return False
            
        asymmetry_ratio = abs(left_distance - right_distance) / max(left_distance, right_distance)
        asymmetrical = asymmetry_ratio > 0.25  # Much higher threshold - 25% difference
        
        self.asymmetry_history.append(asymmetrical)
        return asymmetrical
    
    def detect_fatigue_patterns(self, landmarks):
        """Detect overall fatigue patterns"""
        # Combine multiple subtle indicators
        left_eye_droop = landmarks[159][1] - landmarks[145][1]  # Eyelid drooping
        right_eye_droop = landmarks[386][1] - landmarks[374][1]
        
        # Mouth drooping
        mouth_corners = (landmarks[61][1] + landmarks[291][1]) / 2
        mouth_center = landmarks[13][1]
        mouth_droop = mouth_corners - mouth_center
        
        # Much more restrictive thresholds
        fatigue_indicators = (
            left_eye_droop < -0.015 or   # More restrictive 
            right_eye_droop < -0.015 or  # More restrictive
            mouth_droop > 0.015          # More restrictive
        )
        
        self.fatigue_indicators.append(fatigue_indicators)
        return fatigue_indicators
    
    def detect_head_tilt(self, landmarks):
        """Detect unusual head positioning"""
        # Get key facial points
        nose_tip = landmarks[1]
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        
        # Calculate head tilt angle
        mouth_center = [(left_mouth[0] + right_mouth[0])/2, (left_mouth[1] + right_mouth[1])/2]
        angle = math.atan2(right_mouth[1] - left_mouth[1], right_mouth[0] - left_mouth[0])
        angle_degrees = abs(math.degrees(angle))
        
        # Detect significant head tilt
        head_tilted = angle_degrees > 15  # Threshold for head tilt
        
        self.head_tilt_history.append(head_tilted)
        return head_tilted
        """Detect unusual head positioning"""
        # Get key facial points
        nose_tip = landmarks[1]
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        
        # Calculate head tilt angle
        mouth_center = [(left_mouth[0] + right_mouth[0])/2, (left_mouth[1] + right_mouth[1])/2]
        angle = math.atan2(right_mouth[1] - left_mouth[1], right_mouth[0] - left_mouth[0])
        angle_degrees = abs(math.degrees(angle))
        
        # Detect significant head tilt
        head_tilted = angle_degrees > 15  # Threshold for head tilt
        
        self.head_tilt_history.append(head_tilted)
        return head_tilted
    
    def calculate_blink_rate(self):
        """Calculate blinks per minute"""
        if len(self.blink_history) == 0:
            return 0
        
        blinks_in_window = sum(self.blink_history)
        blinks_per_second = blinks_in_window / len(self.blink_history) * 30  # Assuming 30 FPS
        return blinks_per_second * 60  # Convert to per minute
    
    def assess_distress_level(self):
        """Calculate overall distress score with enhanced indicators"""
        score = 0
        
        # Excessive blinking (normal: 15-20 blinks/minute)
        blink_rate = self.calculate_blink_rate()
        if blink_rate > 25:
            score += 1.5
        elif blink_rate > 35:
            score += 2.5
        elif blink_rate < 8:  # Very low blink rate can also indicate strain
            score += 1
        
        # Frequent squinting
        if len(self.squint_history) > 0:
            squint_percentage = sum(self.squint_history) / len(self.squint_history)
            if squint_percentage > 0.2:
                score += 1.5
            elif squint_percentage > 0.4:
                score += 2.5
        
        # Persistent frowning
        if len(self.frown_history) > 0:
            frown_percentage = sum(self.frown_history) / len(self.frown_history)
            if frown_percentage > 0.3:
                score += 1.5
            elif frown_percentage > 0.5:
                score += 2.5
        
        # Head positioning issues
        if len(self.head_tilt_history) > 0:
            tilt_percentage = sum(self.head_tilt_history) / len(self.head_tilt_history)
            if tilt_percentage > 0.2:
                score += 1
            elif tilt_percentage > 0.4:
                score += 2
        
        # NEW INDICATORS
        
        # Eye rubbing or rapid movements
        if len(self.eye_rubbing_history) > 0:
            rubbing_percentage = sum(self.eye_rubbing_history) / len(self.eye_rubbing_history)
            if rubbing_percentage > 0.15:
                score += 1.5
            elif rubbing_percentage > 0.3:
                score += 2.5
        
        # Temple massage gestures
        if len(self.temple_touch_history) > 0:
            massage_percentage = sum(self.temple_touch_history) / len(self.temple_touch_history)
            if massage_percentage > 0.1:
                score += 1
            elif massage_percentage > 0.2:
                score += 2
        
        # Mouth tension (jaw clenching)
        if len(self.mouth_tension_history) > 0:
            tension_percentage = sum(self.mouth_tension_history) / len(self.mouth_tension_history)
            if tension_percentage > 0.2:
                score += 1.5
            elif tension_percentage > 0.4:
                score += 2.5
        
        # Eye pressure signs
        if len(self.eye_pressure_history) > 0:
            pressure_percentage = sum(self.eye_pressure_history) / len(self.eye_pressure_history)
            if pressure_percentage > 0.15:
                score += 1.5
            elif pressure_percentage > 0.3:
                score += 2.5
        
        # Neck strain
        if len(self.neck_strain_history) > 0:
            strain_percentage = sum(self.neck_strain_history) / len(self.neck_strain_history)
            if strain_percentage > 0.2:
                score += 1
            elif strain_percentage > 0.4:
                score += 2
        
        # Rapid eye movements
        if len(self.rapid_movement_history) > 0:
            rapid_percentage = sum(self.rapid_movement_history) / len(self.rapid_movement_history)
            if rapid_percentage > 0.1:
                score += 1
            elif rapid_percentage > 0.2:
                score += 2
        
        # Facial asymmetry - COMMENTED OUT
        # if len(self.asymmetry_history) > 0:
        #     asymmetry_percentage = sum(self.asymmetry_history) / len(self.asymmetry_history)
        #     if asymmetry_percentage > 0.15:
        #         score += 1.5
        
        # Overall fatigue patterns
        if len(self.fatigue_indicators) > 0:
            fatigue_percentage = sum(self.fatigue_indicators) / len(self.fatigue_indicators)
            if fatigue_percentage > 0.25:
                score += 1
            elif fatigue_percentage > 0.5:
                score += 2
        
        # Combination penalties (multiple indicators together are more significant)
        active_indicators = 0
        if len(self.squint_history) > 0 and sum(self.squint_history) / len(self.squint_history) > 0.2:
            active_indicators += 1
        if len(self.frown_history) > 0 and sum(self.frown_history) / len(self.frown_history) > 0.3:
            active_indicators += 1
        if len(self.head_tilt_history) > 0 and sum(self.head_tilt_history) / len(self.head_tilt_history) > 0.2:
            active_indicators += 1
        if len(self.mouth_tension_history) > 0 and sum(self.mouth_tension_history) / len(self.mouth_tension_history) > 0.2:
            active_indicators += 1
        
        # Bonus score for multiple simultaneous indicators
        if active_indicators >= 3:
            score += 2
        elif active_indicators >= 2:
            score += 1
        
        return min(score, 14)  # Cap at 14 for reasonable scale
    
    def ask_questions(self):
        """Present migraine assessment questions"""
        if self.assessment_active:
            return
            
        self.assessment_active = True
        self.current_answers = []
        
        def question_thread():
            root = tk.Tk()
            root.withdraw()  # Hide the main window
            
            yes_answers = 0
            for i, question in enumerate(self.migraine_questions):
                answer = messagebox.askyesno("Migraine Assessment", question)
                self.current_answers.append(answer)
                if answer:
                    yes_answers += 1
            
            # Assess results
            migraine_likelihood = yes_answers / len(self.migraine_questions)
            
            if migraine_likelihood >= 0.6:
                messagebox.showwarning(
                    "High Migraine Risk", 
                    f"Based on your responses ({yes_answers}/{len(self.migraine_questions)} indicators), "
                    "you may be experiencing a migraine. Consider finding a safe place to rest."
                )
            elif migraine_likelihood >= 0.4:
                messagebox.showinfo(
                    "Moderate Risk", 
                    "You're showing some signs of discomfort. Please drive carefully and "
                    "consider taking a break if symptoms worsen."
                )
            else:
                messagebox.showinfo(
                    "Low Risk", 
                    "Your responses suggest low migraine risk, but continue to monitor your condition."
                )
            
            root.destroy()
            self.assessment_active = False
            self.last_question_time = time.time()
        
        thread = threading.Thread(target=question_thread, daemon=True)
        thread.start()
    
    def process_frame(self, frame):
        """Process each frame for migraine indicators"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process face mesh
        face_results = self.face_mesh.process(rgb_frame)
        
        # Process hands
        hand_results = self.hands.process(rgb_frame)
        
        if face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0]
            
            # Convert landmarks to pixel coordinates
            h, w, _ = frame.shape
            landmarks = []
            for lm in face_landmarks.landmark:
                landmarks.append([lm.x * w, lm.y * h])
            
            # Get hand landmarks if available
            hand_landmarks = hand_results.multi_hand_landmarks if hand_results.multi_hand_landmarks else None
            
            # Detect various indicators (updated with hand tracking)
            squinting = self.detect_squinting(landmarks)
            frowning = self.detect_frowning(landmarks)
            head_tilted = self.detect_head_tilt(landmarks)
            eye_rubbing = self.detect_eye_rubbing_gesture(landmarks, hand_landmarks)
            temple_massage = self.detect_temple_massage_gesture(landmarks, hand_landmarks)
            mouth_tension = self.detect_mouth_tension(landmarks)
            eye_pressure = self.detect_eye_pressure_signs(landmarks)
            neck_strain = self.detect_neck_strain(landmarks)
            rapid_movements = self.detect_rapid_eye_movements(landmarks)
            # facial_asymmetry = self.detect_facial_asymmetry(landmarks)  # COMMENTED OUT
            fatigue_signs = self.detect_fatigue_patterns(landmarks)
            
            # Debug info for hand detection (remove this later if you want)
            if hand_landmarks:
                num_hands = len(hand_landmarks)
                cv2.putText(frame, f"Hands Detected: {num_hands}", (300, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            
            # Blink detection
            left_ear = self.get_eye_aspect_ratio([362, 385, 387, 263, 373, 380], landmarks)
            right_ear = self.get_eye_aspect_ratio([33, 160, 158, 133, 153, 144], landmarks)
            avg_ear = (left_ear + right_ear) / 2.0
            
            if avg_ear < self.blink_threshold:
                self.blink_counter += 1
                self.blink_history.append(1)
            else:
                self.blink_history.append(0)
            
            # Calculate distress score
            self.distress_score = self.assess_distress_level()
            
            # Draw face landmarks
            self.mp_drawing.draw_landmarks(
                frame, face_landmarks, self.mp_face_mesh.FACEMESH_CONTOURS,
                None, self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1)
            )
            
            # Draw hand landmarks if detected with enhanced visibility
            if hand_landmarks:
                for hand_landmark in hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmark, self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=3, circle_radius=4),
                        self.mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=3)
                    )
            
            # Display information on frame
            cv2.putText(frame, f"Distress Score: {self.distress_score:.1f}/14", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Blink Rate: {self.calculate_blink_rate():.1f}/min", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Status indicators with more comprehensive detection
            status_y = 90
            indicators_detected = []
            
            if squinting:
                indicators_detected.append("SQUINTING")
            if frowning:
                indicators_detected.append("FROWNING")
            if head_tilted:
                indicators_detected.append("HEAD TILT")
            if eye_rubbing:
                indicators_detected.append("EYE RUBBING")
            if temple_massage:
                indicators_detected.append("TEMPLE MASSAGE")
            if mouth_tension:
                indicators_detected.append("JAW TENSION")
            if eye_pressure:
                indicators_detected.append("EYE STRAIN")
            if neck_strain:
                indicators_detected.append("NECK STRAIN")
            if rapid_movements:
                indicators_detected.append("RAPID EYE MOVE")
            # if facial_asymmetry:  # COMMENTED OUT
            #     indicators_detected.append("ASYMMETRY")
            if fatigue_signs:
                indicators_detected.append("FATIGUE SIGNS")
            
            # Display active indicators
            for i, indicator in enumerate(indicators_detected):
                color = (0, 0, 255) if i < 6 else (0, 165, 255)  # Red for first 6, orange for rest
                cv2.putText(frame, indicator, (10, status_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                status_y += 20
            
            # Show total active indicators
            cv2.putText(frame, f"Active Indicators: {len(indicators_detected)}", (300, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Update previous landmarks for movement detection
            self.previous_landmarks = landmarks
            
            # Check if we should trigger questions
            current_time = time.time()
            if (self.distress_score >= self.distress_threshold and 
                not self.assessment_active and 
                current_time - self.last_question_time > self.question_cooldown):
                
                cv2.putText(frame, "HIGH DISTRESS - ASSESSMENT TRIGGERED", (10, status_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                self.ask_questions()
        
        return frame
    
    def run(self):
        """Main loop for webcam processing"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not access webcam")
            return
        
        print("Migraine Detection System Started")
        print("Press 'q' to quit")
        print("System will automatically assess for migraine indicators...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process frame for migraine detection
            processed_frame = self.process_frame(frame)
            
            # Display the frame
            cv2.imshow('Migraine Detection System', processed_frame)
            
            # Break loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()

# Run the migraine detection system
if __name__ == "__main__":
    detector = MigraineLiveDetector()
    detector.run()