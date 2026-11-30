import cv2,time,joblib,pygame,pandas as pd,mediapipe as mp,sqlite3
from scipy.spatial import distance
from ultralytics import YOLO
from flask import Flask,render_template,Response,request,redirect,url_for,session,flash,jsonify
from werkzeug.security import generate_password_hash,check_password_hash

app=Flask(__name__)
app.secret_key="super_secret_key_for_fatigue_app"
DATABASE="driveguard.db"

def get_db_connection():
    conn=sqlite3.connect(DATABASE);conn.row_factory=sqlite3.Row;return conn

def init_database():
    conn=get_db_connection()
    conn.execute("""CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT,email TEXT NOT NULL UNIQUE,password TEXT NOT NULL,created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    conn.commit();conn.close()

init_database()

# ==================== MODELS ====================
MODEL_PATH="best_fatigue_model.pkl"
FEATURE_PATH="fatigue_features.pkl"
BUZZER_PATH="buzzer.mp3"

try:
    model=joblib.load(MODEL_PATH);print("Fatigue model loaded successfully")
except Exception as e:
    print("Model loading error:",e);model=None

try:
    features=joblib.load(FEATURE_PATH);print("Features loaded:",features)
except Exception as e:
    print("Feature loading error:",e);features=["ear","mar","blink_count","eye_closed_duration","yawn_count"]

try:
    yolo=YOLO("yolov8n.pt");print("YOLO loaded successfully")
except Exception as e:
    print("YOLO loading error:",e);yolo=None

# ==================== MEDIAPIPE ====================
face_mesh=mp.solutions.face_mesh.FaceMesh(static_image_mode=False,max_num_faces=1,refine_landmarks=True,min_detection_confidence=0.55,min_tracking_confidence=0.55)

# ==================== BUZZER ====================
try:
    pygame.mixer.init();audio_ok=True
except:
    audio_ok=False

alarm_played=False

def play_alarm():
    global alarm_played
    if alarm_played or not audio_ok:return
    try:
        pygame.mixer.music.load(BUZZER_PATH);pygame.mixer.music.play();alarm_played=True
    except Exception as e:print("Audio error:",e)

def stop_alarm():
    global alarm_played
    try:
        if audio_ok:pygame.mixer.music.stop()
        alarm_played=False
    except:pass

# ==================== LANDMARKS ====================
LEFT_EYE=[33,160,158,133,153,144]
RIGHT_EYE=[362,385,387,263,373,380]
MOUTH=[61,291,81,178,13,14]

# ==================== THRESHOLDS ====================
EAR_THRESHOLD=0.23
MAR_THRESHOLD=0.55
EYE_CLOSE_TIME=2.0
BLINK_LIMIT=25
YAWN_LIMIT=10
FATIGUE_DISPLAY_TIME=2.0

# Blink stability
MIN_BLINK_TIME=0.08
MAX_BLINK_TIME=0.60
BLINK_COOLDOWN=0.25

# ==================== LIVE DATA ====================
live_fatigue_data={
    "ear":0.0,
    "mar":0.0,
    "blink_count":0,
    "yawn_count":0,
    "eye_closed_duration":0.0,
    "status":"ALERT",
    "reason":"Normal",
    "model_prediction":"ALERT",
    "model_message":"Model prediction: Driver is alert.",
    "face_status":"Face Forward",
    "alert_message":"Driver alertness is within the normal range."
}

# ==================== EAR / MAR ====================
def calculate_ear(eye):
    a=distance.euclidean(eye[1],eye[5])
    b=distance.euclidean(eye[2],eye[4])
    c=distance.euclidean(eye[0],eye[3])
    return (a+b)/(2*c) if c else 0.0

def calculate_mar(mouth):
    a=distance.euclidean(mouth[2],mouth[3])
    b=distance.euclidean(mouth[4],mouth[5])
    c=distance.euclidean(mouth[0],mouth[1])
    return (a+b)/(2*c) if c else 0.0

# ==================== STRICT SIDE-FACE CHECK ====================
def is_face_frontal(points,w,h):
    try:
        # Main face landmarks
        left_outer=points[33]
        right_outer=points[263]
        left_inner=points[133]
        right_inner=points[362]
        nose=points[1]
        left_cheek=points[234]
        right_cheek=points[454]

        # Face width
        face_width=distance.euclidean(left_outer,right_outer)
        if face_width<w*0.12:return False

        # Eye separation
        eye_sep=abs(right_outer[0]-left_outer[0])
        if eye_sep<w*0.10:return False

        # Distance from nose to both eye corners
        left_nose_dist=abs(nose[0]-left_outer[0])
        right_nose_dist=abs(right_outer[0]-nose[0])

        if left_nose_dist<1 or right_nose_dist<1:return False

        # Strong left/right asymmetry means turned face
        nose_ratio=min(left_nose_dist,right_nose_dist)/max(left_nose_dist,right_nose_dist)
        if nose_ratio<0.52:return False

        # Inner eye distances
        left_eye_width=distance.euclidean(left_outer,left_inner)
        right_eye_width=distance.euclidean(right_outer,right_inner)

        if left_eye_width<2 or right_eye_width<2:return False

        eye_ratio=min(left_eye_width,right_eye_width)/max(left_eye_width,right_eye_width)
        if eye_ratio<0.55:return False

        # Cheek symmetry
        left_face=abs(nose[0]-left_cheek[0])
        right_face=abs(right_cheek[0]-nose[0])

        if left_face<1 or right_face<1:return False

        cheek_ratio=min(left_face,right_face)/max(left_face,right_face)
        if cheek_ratio<0.50:return False

        # Nose must stay close to center between eyes
        eye_mid=(left_outer[0]+right_outer[0])/2
        if abs(nose[0]-eye_mid)>eye_sep*0.28:return False

        return True
    except:
        return False

# ==================== MODEL ====================
def get_model_prediction(ear,mar,blinks,eye_time,yawns):
    if model is None:return "UNAVAILABLE"
    try:
        data=pd.DataFrame([[ear,mar,blinks,eye_time,yawns]],columns=features)
        pred=model.predict(data)[0]
        try:
            return "FATIGUED" if int(pred)==1 else "ALERT"
        except:
            text=str(pred).upper()
            return "FATIGUED" if "FATIG" in text or "TIRED" in text else "ALERT"
    except Exception as e:
        print("Prediction error:",e);return "UNAVAILABLE"

# ==================== VIDEO ====================
def generate_frames():
    global live_fatigue_data

    blink_count=0
    blink_started=False
    blink_start_time=None
    last_blink_time=0

    eye_closed_start=None

    yawn_count=0
    yawn_started=False
    yawn_start_time=None

    status="ALERT"
    reason="Normal"
    fatigue_start=None
    fatigue_active=False

    last_box=None
    frame_count=0

    cap=cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera could not be opened");return

    while cap.isOpened():
        ret,frame=cap.read()
        if not ret:break

        frame=cv2.flip(frame,1)
        now=time.time()
        frame_count+=1

        EAR=0.0
        MAR=0.0
        eye_duration=0.0
        valid_face=False

        # ==================== YOLO PERSON ====================
        if yolo is not None and frame_count%5==0:
            try:
                small=cv2.resize(frame,(320,240))
                results=yolo(small,conf=0.40,verbose=False)
                found=False

                for result in results:
                    for box in result.boxes:
                        if int(box.cls[0])==0:
                            x1,y1,x2,y2=map(int,box.xyxy[0])
                            sx=frame.shape[1]/320
                            sy=frame.shape[0]/240
                            last_box=(int(x1*sx),int(y1*sy),int(x2*sx),int(y2*sy))
                            found=True
                            break
                    if found:break

                if not found:last_box=None
            except Exception as e:
                print("YOLO error:",e)

        # ONLY PERSON BOX ON CAMERA
        if last_box:
            x1,y1,x2,y2=last_box
            box_color=(0,0,255) if status=="FATIGUED" else (0,255,0)
            cv2.rectangle(frame,(x1,y1),(x2,y2),box_color,2)

        # ==================== MEDIAPIPE ====================
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        result=face_mesh.process(rgb)

        if result.multi_face_landmarks:
            landmarks=result.multi_face_landmarks[0]
            h,w,_=frame.shape
            points=[(int(lm.x*w),int(lm.y*h)) for lm in landmarks.landmark]

            frontal=is_face_frontal(points,w,h)

            if frontal:
                valid_face=True
                live_fatigue_data["face_status"]="Face Forward"

                left_eye=[points[i] for i in LEFT_EYE]
                right_eye=[points[i] for i in RIGHT_EYE]
                mouth=[points[i] for i in MOUTH]

                # ==================== EAR / MAR ====================
                left_ear=calculate_ear(left_eye)
                right_ear=calculate_ear(right_eye)
                EAR=(left_ear+right_ear)/2
                MAR=calculate_mar(mouth)

                # ==================== BLINK ====================
                if EAR<EAR_THRESHOLD:
                    if not blink_started:
                        blink_started=True
                        blink_start_time=now
                else:
                    if blink_started:
                        closed_time=now-blink_start_time
                        blink_started=False
                        blink_start_time=None

                        # Count only a genuine short closure
                        if MIN_BLINK_TIME<=closed_time<=MAX_BLINK_TIME and now-last_blink_time>=BLINK_COOLDOWN:
                            blink_count+=1
                            last_blink_time=now

                # ==================== EYE CLOSURE ====================
                if EAR<EAR_THRESHOLD and MAR<=MAR_THRESHOLD:
                    if eye_closed_start is None:
                        eye_closed_start=now
                    eye_duration=now-eye_closed_start
                else:
                    eye_closed_start=None
                    eye_duration=0.0
                # ==================== YAWN ====================
                if MAR>MAR_THRESHOLD:
                    if not yawn_started:
                        yawn_started=True
                        yawn_start_time=now
                else:
                    if yawn_started:
                        yawn_time=now-yawn_start_time
                        yawn_started=False
                        yawn_start_time=None

                        # Require a meaningful mouth-open event
                        if yawn_time>=0.40:
                            yawn_count+=1

                # ==================== TRAINED MODEL ====================
                model_prediction=get_model_prediction(EAR,MAR,blink_count,eye_duration,yawn_count)

                # ==================== FATIGUE ====================
                eye_fatigue=eye_duration>=EYE_CLOSE_TIME
                blink_fatigue=blink_count>=BLINK_LIMIT
                yawn_fatigue=yawn_count>=YAWN_LIMIT

                fatigue=eye_fatigue or blink_fatigue or yawn_fatigue

                if fatigue and not fatigue_active:
                    status="FATIGUED"
                    fatigue_active=True
                    fatigue_start=now

                    if eye_fatigue:
                        reason="Prolonged Eye Closure"
                    elif blink_fatigue:
                        reason="Frequent Blinking"
                    else:
                        reason="Repeated Yawning"

                    play_alarm()

                if fatigue_active and now-fatigue_start>=FATIGUE_DISPLAY_TIME:
                    status="ALERT"
                    reason="Normal"
                    fatigue_active=False
                    fatigue_start=None

                    blink_count=0
                    yawn_count=0
                    blink_started=False
                    yawn_started=False
                    blink_start_time=None
                    yawn_start_time=None
                    eye_closed_start=None
                    eye_duration=0.0

                    stop_alarm()

                # ==================== LIVE DATA ====================
                live_fatigue_data["ear"]=round(float(EAR),2)
                live_fatigue_data["mar"]=round(float(MAR),2)
                live_fatigue_data["blink_count"]=int(blink_count)
                live_fatigue_data["yawn_count"]=int(yawn_count)
                live_fatigue_data["eye_closed_duration"]=round(float(eye_duration),2)
                live_fatigue_data["status"]=status
                live_fatigue_data["reason"]=reason
                live_fatigue_data["model_prediction"]=model_prediction

                if model_prediction=="FATIGUED":
                    live_fatigue_data["model_message"]="Model prediction: Fatigue detected."
                elif model_prediction=="ALERT":
                    live_fatigue_data["model_message"]="Model prediction: Driver is alert."
                else:
                    live_fatigue_data["model_message"]="Model prediction: Unavailable."

                if status=="FATIGUED":
                    live_fatigue_data["alert_message"]=f"Fatigue detected: {reason}. Please stop the vehicle safely and take rest."
                else:
                    live_fatigue_data["alert_message"]="Driver alertness is within the normal range."

                # ==================== MEDIAPIPE MARKS ONLY ====================
                # These are the ONLY face overlays.
                for p in left_eye+right_eye:
                    cv2.circle(frame,p,2,(0,255,0),-1)

                for p in mouth:
                    cv2.circle(frame,p,2,(0,0,255),-1)

            else:
                # ==================== SIDE FACE ====================
                live_fatigue_data["face_status"]="Side Face"

                # Never count side-face eye events
                blink_started=False
                blink_start_time=None
                yawn_started=False
                yawn_start_time=None
                eye_closed_start=None
                eye_duration=0.0
                EAR=0.0
                MAR=0.0

                # Do not draw landmarks for rejected profile face

        else:
            # ==================== NO FACE ====================
            live_fatigue_data["face_status"]="Face Not Detected"
            live_fatigue_data["ear"]=0.0
            live_fatigue_data["mar"]=0.0
            live_fatigue_data["eye_closed_duration"]=0.0

            blink_started=False
            blink_start_time=None
            yawn_started=False
            yawn_start_time=None
            eye_closed_start=None

        # ==================== CLEAN VIDEO ====================
        # NO TEXT IS DRAWN HERE.
        # Only YOLO person box + MediaPipe landmarks.

        ret,buffer=cv2.imencode(".jpg",frame)
        if ret:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+buffer.tobytes()+b"\r\n"

    cap.release()
    stop_alarm()

# ==================== ROUTES ====================
@app.route("/")
def dashboard():
    return render_template("dashboard.html")

@app.route("/register",methods=["GET","POST"])
def register():
    if request.method=="POST":
        email=request.form.get("email","").strip().lower()
        password=request.form.get("password","")
        conn=get_db_connection()
        existing=conn.execute("SELECT id FROM users WHERE email=?",(email,)).fetchone()

        if existing:
            conn.close()
            flash("User already exists! Please login.")
            return redirect(url_for("login"))

        conn.execute("INSERT INTO users(email,password) VALUES(?,?)",(email,generate_password_hash(password)))
        conn.commit()
        conn.close()
        flash("Registration Successful! Please login.")
        return redirect(url_for("login"))

    return render_template("register.html")

@app.route("/login",methods=["GET","POST"])
def login():
    if request.method=="POST":
        email=request.form.get("email","").strip().lower()
        password=request.form.get("password","")
        conn=get_db_connection()
        user=conn.execute("SELECT * FROM users WHERE email=?",(email,)).fetchone()
        conn.close()

        if user and check_password_hash(user["password"],password):
            session["user"]=user["email"]
            session["user_id"]=user["id"]
            flash("Login Successful!")
            return redirect(url_for("prediction"))

        flash("Invalid email or password!")

    return render_template("login.html")

@app.route("/prediction")
def prediction():
    if "user" not in session:
        flash("Please log in first to access the detection pipeline.")
        return redirect(url_for("login"))
    return render_template("prediction.html")

@app.route("/video_feed")
def video_feed():
    if "user" not in session:return "Unauthorized",401
    return Response(generate_frames(),mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/fatigue_status")
def fatigue_status():
    if "user" not in session:return jsonify({"error":"Unauthorized"}),401
    return jsonify(live_fatigue_data)

@app.route("/analysis")
def analysis():
    return render_template("analysis.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/logout")
def logout():
    session.pop("user",None)
    stop_alarm()
    flash("Logged out successfully.")
    return redirect(url_for("dashboard"))

if __name__=="__main__":
    print("\n"+"="*55)
    print("SERVER LIVE: http://127.0.0.1:5000/")
    print("="*55+"\n")
    app.run(debug=True,use_reloader=False,port=5000)