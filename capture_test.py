import cv2
import requests

API_ENROLL = "http://127.0.0.1:8000/enroll-angle"
API_VERIFY = "http://127.0.0.1:8000/verify"
API_USERS  = "http://127.0.0.1:8000/users"

cap = cv2.VideoCapture(0)

print("Kontrol:")
print("  r = REGISTER (5 foto, tekan SPASI tiap foto)")
print("  v = VERIFY / PRESENSI")
print("  [ = pilih user sebelumnya (yang sudah terdaftar)")
print("  ] = pilih user berikutnya (yang sudah terdaftar)")
print("  u = refresh daftar user dari server")
print("  n = input nama manual (opsional)")
print("  q = quit")


def fetch_users():
    try:
        resp = requests.get(API_USERS, timeout=5)
        if resp.status_code != 200:
            print("[WARN] Gagal ambil users:", resp.status_code, resp.text)
            return []
        data = resp.json()
        return data.get("users", [])
    except Exception as e:
        print("[WARN] Error fetch users:", e)
        return []


def send_enroll(frame, user_id, angle_type):
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        print("Gagal encode frame")
        return

    files = {"image": ("frame.jpg", buf.tobytes(), "image/jpeg")}
    data = {"user_id": user_id, "angle_type": angle_type}

    resp = requests.post(API_ENROLL, data=data, files=files)
    print("ENROLL:", resp.status_code, resp.text)


def send_verify(frame, user_id):
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        print("Gagal encode frame")
        return

    files = {"image": ("frame.jpg", buf.tobytes(), "image/jpeg")}
    data = {"user_id": user_id}

    resp = requests.post(API_VERIFY, data=data, files=files)
    print("VERIFY:", resp.status_code, resp.text)


# =========================
# Init user list
# =========================
users = fetch_users()
user_idx = 0

if users:
    current_user = users[user_idx]
    print(f"[INFO] User aktif dari DB: {current_user}")
else:
    current_user = input("DB kosong. Masukkan nama user awal: ").strip()
    print(f"[INFO] User aktif manual: {current_user}")

# =========================
# Register mode
# =========================
REGISTER_TOTAL = 5
register_mode = False
register_count = 0


while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal baca kamera")
        break

    display = frame.copy()

    # Overlay utama
    cv2.putText(
        display,
        f"USER: {current_user}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    # Overlay daftar user (biar jelas bisa switch)
    if users:
        cv2.putText(
            display,
            f"DB USERS: {len(users)} | idx: {user_idx+1}/{len(users)}  ([/]=switch, u=refresh)",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
    else:
        cv2.putText(
            display,
            "DB USERS: 0 (tekan n untuk set nama, r untuk register)",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    # Overlay register
    if register_mode:
        cv2.putText(
            display,
            f"REGISTER {register_count}/{REGISTER_TOTAL} | SPACE = capture",
            (10, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

    cv2.imshow("Face Capture", display)
    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord("q"):
        break

    # Refresh daftar user dari server
    elif key == ord("u") and not register_mode:
        users = fetch_users()
        if users:
            user_idx = max(0, min(user_idx, len(users) - 1))
            current_user = users[user_idx]
            print(f"[INFO] Users refreshed. Current user: {current_user}")
        else:
            print("[INFO] Users kosong / gagal fetch")

    # Switch user previous
    elif key == ord("[") and not register_mode:
        if users:
            user_idx = (user_idx - 1) % len(users)
            current_user = users[user_idx]
            print(f"[INFO] Switch user: {current_user}")

    # Switch user next
    elif key == ord("]") and not register_mode:
        if users:
            user_idx = (user_idx + 1) % len(users)
            current_user = users[user_idx]
            print(f"[INFO] Switch user: {current_user}")

    # Input manual (opsional)
    elif key == ord("n") and not register_mode:
        name = input("Masukkan nama user: ").strip()
        if name:
            current_user = name
            print(f"[INFO] User aktif manual: {current_user}")

    # Masuk REGISTER mode (5 foto)
    elif key == ord("r") and not register_mode:
        if not current_user:
            print("[WARN] user kosong. tekan n untuk set nama.")
            continue
        register_mode = True
        register_count = 0
        print(
            f"[REGISTER] Mulai register {REGISTER_TOTAL} foto untuk '{current_user}'. "
            "Atur pose (depan, kiri, kanan, atas, bawah), tekan SPASI tiap foto."
        )

    # Capture REGISTER
    elif key == 32 and register_mode:  # SPACE
        angle = f"register_{register_count+1}"
        send_enroll(frame, current_user, angle)
        register_count += 1

        if register_count >= REGISTER_TOTAL:
            register_mode = False
            print("[REGISTER] Selesai register semua foto")

            # setelah register, refresh users otomatis biar bisa langsung switch
            users = fetch_users()
            if users:
                # set current_user ke user yg baru saja di-register jika ada
                if current_user in users:
                    user_idx = users.index(current_user)
                else:
                    user_idx = 0
                    current_user = users[user_idx]
                print(f"[INFO] Users refreshed. Current user: {current_user}")

    # VERIFY / PRESENSI
    elif key == ord("v") and not register_mode:
        if not current_user:
            print("[WARN] user kosong. tekan n untuk set nama.")
            continue
        send_verify(frame, current_user)

cap.release()
cv2.destroyAllWindows()
