import cv2
import mediapipe as mp
import numpy as np
import time

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# All landmarks: bright green dots, bright green bones
JOINT_SPEC = mp_drawing.DrawingSpec(color=(0, 255, 80),  thickness=2, circle_radius=4)
BONE_SPEC  = mp_drawing.DrawingSpec(color=(0, 220, 80),  thickness=2)

# Active arm: bigger brighter
ACTIVE_COLOR   = (0, 255, 80)
ACTIVE_OUTLINE = (255, 255, 255)
ANGLE_COLOR    = (0, 230, 255)   # cyan arc
TEXT_COLOR     = (0, 255, 180)

class PoseAnalyzer:
    def __init__(self):
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55
        )
        # Rest gap between reps (seconds)
        self.REST_SECS   = 2.0
        self.resting     = False
        self.rest_start  = 0.0

    def _angle(self, a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        rad = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        ang = np.abs(rad * 180.0 / np.pi)
        return 360 - ang if ang > 180 else ang

    def _accuracy(self, angle, phase):
        if phase == 'up':
            if angle < 45:   return 98
            elif angle < 60: return 90
            elif angle < 80: return 72
            else:            return 45
        else:
            if angle > 160:   return 98
            elif angle > 145: return 88
            elif angle > 120: return 65
            else:             return 45

    def _arc(self, img, cx, cy, angle):
        cv2.ellipse(img, (cx,cy), (36,36), -90, 0, 360, (30,30,30),  3, cv2.LINE_AA)
        cv2.ellipse(img, (cx,cy), (36,36), -90, 0, int(angle), ANGLE_COLOR, 3, cv2.LINE_AA)

    def analyze(self, frame, rep_count=0, phase='down'):
        h, w = frame.shape[:2]
        now  = time.time()

        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)
        annotated = frame.copy()

        # ── REST GAP between reps ──
        rest_remaining = 0
        if self.resting:
            elapsed = now - self.rest_start
            rest_remaining = max(0, self.REST_SECS - elapsed)
            if rest_remaining <= 0:
                self.resting = False

        # ── No landmark found ──
        if not results.pose_landmarks:
            overlay = annotated.copy()
            cv2.rectangle(overlay, (0,0), (w,60), (0,0,0), -1)
            cv2.putText(overlay, "Searching... Stand back, show full arm",
                        (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,200,255), 2, cv2.LINE_AA)
            return {"feedback":"No body detected — step back so shoulder to wrist is visible.",
                    "accuracy":0,"angle":0,"repCount":rep_count,"phase":phase,
                    "landmark_status":"missing","resting":self.resting,
                    "rest_remaining":round(rest_remaining,1),
                    "annotated_frame_raw":overlay}

        lm = results.pose_landmarks.landmark

        # ── Draw ALL 33 landmarks in green ──
        mp_drawing.draw_landmarks(
            annotated, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=JOINT_SPEC,
            connection_drawing_spec=BONE_SPEC
        )

        # ── Pick best visible arm ──
        lv = lm[mp_pose.PoseLandmark.LEFT_ELBOW].visibility
        rv = lm[mp_pose.PoseLandmark.RIGHT_ELBOW].visibility
        if lv >= rv:
            SH,EL,WR,side = (lm[mp_pose.PoseLandmark.LEFT_SHOULDER],
                              lm[mp_pose.PoseLandmark.LEFT_ELBOW],
                              lm[mp_pose.PoseLandmark.LEFT_WRIST], "L")
        else:
            SH,EL,WR,side = (lm[mp_pose.PoseLandmark.RIGHT_SHOULDER],
                              lm[mp_pose.PoseLandmark.RIGHT_ELBOW],
                              lm[mp_pose.PoseLandmark.RIGHT_WRIST], "R")

        sh_px = (int(SH.x*w), int(SH.y*h))
        el_px = (int(EL.x*w), int(EL.y*h))
        wr_px = (int(WR.x*w), int(WR.y*h))

        # Active arm — thicker green highlight
        cv2.line(annotated, sh_px, el_px, ACTIVE_COLOR, 5, cv2.LINE_AA)
        cv2.line(annotated, el_px, wr_px, ACTIVE_COLOR, 5, cv2.LINE_AA)
        for px in [sh_px, el_px, wr_px]:
            cv2.circle(annotated, px, 13, ACTIVE_COLOR,   -1, cv2.LINE_AA)
            cv2.circle(annotated, px, 13, ACTIVE_OUTLINE,  2, cv2.LINE_AA)

        angle = self._angle([SH.x,SH.y],[EL.x,EL.y],[WR.x,WR.y])
        self._arc(annotated, el_px[0], el_px[1], angle)

        # Angle label
        ox = 22 if el_px[0] < w//2 else -80
        cv2.putText(annotated, f"{int(angle)}", (el_px[0]+ox, el_px[1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, TEXT_COLOR, 3, cv2.LINE_AA)
        cv2.putText(annotated, "deg", (el_px[0]+ox, el_px[1]+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1, cv2.LINE_AA)

        # ── Rep logic (skip if resting) ──
        new_phase = phase
        new_reps  = rep_count
        feedback  = ""

        if self.resting:
            feedback = f"Rest... {rest_remaining:.1f}s"
        else:
            if phase == 'down' and angle < 60:
                new_phase = 'up'
                feedback  = "Great flex! Now slowly lower your arm back down."
            elif phase == 'up' and angle > 150:
                new_phase  = 'down'
                new_reps   = rep_count + 1
                feedback   = f"Rep {new_reps} done! Rest and get ready."
                self.resting    = True
                self.rest_start = now
            else:
                if phase == 'down':
                    feedback = "Raise your forearm slowly toward your shoulder." if angle > 110 \
                               else "Keep raising — bring your hand to your shoulder!"
                else:
                    feedback = "Hold the flex, then slowly lower your arm." if angle < 110 \
                               else "Good — fully extend your arm downward."

        accuracy = self._accuracy(angle, new_phase)

        # ── HUD: clean dark panel top-left ──
        cv2.rectangle(annotated, (0,0), (200,128), (0,0,0,180), -1)
        cv2.rectangle(annotated, (0,0), (200,128), (0,180,60), 1)
        cv2.putText(annotated, f"Arm:   {side}",       (10,26),  cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180,180,180), 1, cv2.LINE_AA)
        cv2.putText(annotated, f"Angle: {int(angle)}", (10,52),  cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0,255,180),   2, cv2.LINE_AA)
        cv2.putText(annotated, f"Reps:  {new_reps}",   (10,78),  cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0,255,80),    2, cv2.LINE_AA)
        cv2.putText(annotated, f"Acc:   {int(accuracy)}%",(10,104),cv2.FONT_HERSHEY_SIMPLEX,0.72,(255,200,0),   2, cv2.LINE_AA)

        # ── Bottom banner ──
        phase_text  = "FLEX UP" if new_phase=='up' else "EXTEND DOWN"
        phase_col   = (0,220,100) if new_phase=='up' else (0,160,255)
        cv2.rectangle(annotated, (0,h-48),(w,h),(0,0,0),-1)
        cv2.putText(annotated, f">>> {phase_text} <<<", (w//2-110,h-14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, phase_col, 2, cv2.LINE_AA)

        # Rest countdown on video
        if self.resting and rest_remaining > 0:
            rc_text = f"REST  {rest_remaining:.1f}s"
            cv2.putText(annotated, rc_text, (w//2-80, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255,220,0), 3, cv2.LINE_AA)

        return {
            "feedback":            feedback,
            "accuracy":            int(accuracy),
            "angle":               round(angle,1),
            "repCount":            new_reps,
            "phase":               new_phase,
            "landmark_status":     "ok",
            "resting":             self.resting,
            "rest_remaining":      round(rest_remaining,1),
            "annotated_frame_raw": annotated
        }
