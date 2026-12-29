import carla, random, time, csv, queue
import numpy as np
import cv2
from ultralytics import YOLO

USE_YOLO = True
MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH) if USE_YOLO else None
print("[MODEL] Loaded", MODEL_PATH, "USE_YOLO:", USE_YOLO)
pothole_photo = cv2.imread("pothole2.jpeg")
print("[PHOTO] Loaded:", pothole_photo is not None)

pothole_dataset = [
    {"id": "pothole_1", "x": 120, "y": 1.5, "radius": 1.0},
    {"id": "pothole_2", "x": 235, "y": 1.5, "radius": 1.2},
    {"id": "pothole_3", "x": 330, "y": 1.5, "radius": 0.9},
    {"id": "pothole_4", "x": 440, "y": 1.5, "radius": 1.1},
]
opp_x = [340.0, 480.0]
opp_speeds = [3.5, 1.0]

client = carla.Client("127.0.0.1", 2000)
client.set_timeout(120.0)

opendrive_xml = """<?xml version="1.0" encoding="UTF-8"?><OpenDRIVE>
<header revMajor="1" revMinor="5" name="Kerala_Road" version="1.0" vendor="CARLA"/>
<road name="Main_Road" length="500" id="1" junction="-1">
<planView><geometry s="0" x="0" y="0" hdg="0" length="500"><line/></geometry></planView>
<lanes><laneSection s="0"><center><lane id="0" type="none"/></center><left><lane id="1" type="driving"><width sOffset="0" a="3.2"/></lane></left><right><lane id="-1" type="driving"><width sOffset="0" a="3.2"/></lane></right></laneSection></lanes>
</road></OpenDRIVE>"""

params = carla.OpendriveGenerationParameters()
params.vertex_distance = 2.0
params.max_road_length = 500.0
params.wall_height = 0.0
params.additional_width = 1.0
world = client.generate_opendrive_world(opendrive_xml, params)
time.sleep(3)

settings = world.get_settings()
settings.synchronous_mode = False
settings.fixed_delta_seconds = None
world.apply_settings(settings)

blueprints = world.get_blueprint_library()
world.set_weather(carla.WeatherParameters(cloudiness=15, sun_altitude_angle=75))

# Only lane dashes and poles. NO pothole boxes.
for x in range(0, 500, 10):
    world.debug.draw_box(carla.BoundingBox(carla.Location(x=x, y=5.5, z=1.5),
        carla.Vector3D(0.15, 0.15, 1.5)), carla.Rotation(), 0.05, carla.Color(255,0,0), 0)
    world.debug.draw_box(carla.BoundingBox(carla.Location(x=x, y=-5.5, z=1.5),
        carla.Vector3D(0.15, 0.15, 1.5)), carla.Rotation(), 0.05, carla.Color(0,0,255), 0)
    world.debug.draw_box(carla.BoundingBox(carla.Location(x=x, y=5.5, z=1.5),
        carla.Vector3D(0.15, 0.15, 1.5)), carla.Rotation(), 0.05, carla.Color(255,0,0), 0)
    world.debug.draw_box(carla.BoundingBox(carla.Location(x=x, y=-5.5, z=1.5),
        carla.Vector3D(0.15, 0.15, 1.5)), carla.Rotation(), 0.05, carla.Color(0,0,255), 0)

vehicle_bps = blueprints.filter("vehicle.*")
four_wheelers = [bp for bp in vehicle_bps if bp.has_attribute("number_of_wheels")
                 and int(bp.get_attribute("number_of_wheels").as_int()) == 4]
actors, opp_actors = [], []
for x in opp_x:
    v = world.try_spawn_actor(random.choice(four_wheelers),
        carla.Transform(carla.Location(x=x, y=-1.5, z=0.5), carla.Rotation(yaw=180)))
    if v:
        v.set_simulate_physics(False); actors.append(v); opp_actors.append(v)

ego = world.try_spawn_actor(blueprints.find("vehicle.tesla.model3"),
    carla.Transform(carla.Location(x=10, y=1.5, z=0.5), carla.Rotation(yaw=0)))
if ego is None: raise RuntimeError("Ego spawn failed, restart CARLA")
actors.append(ego); ego.set_simulate_physics(False)

cam_bp = blueprints.find("sensor.camera.rgb")
cam_bp.set_attribute("image_size_x", "320")
cam_bp.set_attribute("image_size_y", "240")
cam_bp.set_attribute("fov", "90")
cam_bp.set_attribute("sensor_tick", "0.25")
camera = world.spawn_actor(cam_bp,
    carla.Transform(carla.Location(x=1.5, z=1.4), carla.Rotation(pitch=-15)), attach_to=ego)
actors.append(camera)
img_queue = queue.Queue(maxsize=2)
def on_image(img):
    if img_queue.full():
        try: img_queue.get_nowait()
        except queue.Empty: pass
    img_queue.put(img)
camera.listen(on_image)

spectator = world.get_spectator()
LANE_EGO, LANE_OPP = 1.5, -1.5
target_y, avoiding, return_x, state = LANE_EGO, False, 0, "DRIVE"
rows, frame = [], 0
yolo_detected, yolo_conf = False, 0.0
car_x, car_y = 10.0, LANE_EGO
dist, pothole_dy = 999, 0.0
DT = 0.10

def opposite_free(ego_x):
    # Bigger safety gap: no vehicle 20m behind to 65m ahead in opposite lane
    return all(not (-15 < (x - ego_x) < 45) for x in opp_x)

def opp_ahead_close(ego_x, gap=32):
    return any(0 < (x - ego_x) < gap for x in opp_x)

print("=== START: Original pothole, AVOID only if opposite lane fully free ===")
try:
    for step in range(10000):
        frame += 1
        image = None
        while True:
            try: image = img_queue.get_nowait()
            except queue.Empty: break
        if image is not None:
            arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
                (image.height, image.width, 4))[:, :, :3].copy()

            # ORIGINAL pothole photo flat on road, at pothole position
            if pothole_photo is not None and dist < 40:
                w = int(max(40, min(270, 2400 / max(dist, 1))))
                h = int(w * 0.45)
                patch = cv2.resize(pothole_photo, (w, h))
                # far = higher in image, near = lower. Side shift if ego changed lane
                cx = int(160 + pothole_dy * 55)
                cy = int(215 - min(dist, 40) * 1.6)
                x1, y1 = cx - w//2, cy - h//2
                x2, y2 = x1 + w, y1 + h
                # clip safely at image border
                ix1, iy1 = max(x1, 0), max(y1, 0)
                ix2, iy2 = min(x2, 320), min(y2, 240)
                if ix2 > ix1 and iy2 > iy1:
                    px1, py1 = ix1 - x1, iy1 - y1
                    px2, py2 = px1 + (ix2 - ix1), py1 + (iy2 - iy1)
                    mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.ellipse(mask, (w//2, h//2), (w//2, h//2), 0, 0, 360, 255, -1)
                    roi = arr[iy1:iy2, ix1:ix2]
                    arr[iy1:iy2, ix1:ix2] = np.where(
                        mask[py1:py2, px1:px2, None] > 0, patch[py1:py2, px1:px2], roi)

            if USE_YOLO and frame % 5 == 0:
                res = model(arr, conf=0.55, verbose=False)[0]
                yolo_detected = len(res.boxes) > 0
                yolo_conf = float(res.boxes.conf.max()) if yolo_detected else 0.0
                for b in res.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    cv2.rectangle(arr, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(arr, f"pothole {float(b.conf):.2f}", (x1, max(y1-5,10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            cv2.putText(arr, f"{state} x:{car_x:.0f}m YOLO:{yolo_detected} {yolo_conf:.2f}",
                        (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
            cv2.imshow("Ego Camera YOLO best.pt", arr)
        if cv2.waitKey(1) & 0xFF == ord("q"): break

        closest, dist = None, 999
        for p in pothole_dataset:
            dx = p["x"] - car_x
            if 0 < dx < dist:
                closest, dist = p, dx
                pothole_dy = p["y"] - car_y

        forward, state = 7.0, "DRIVE"
        if avoiding:
            state, forward = "AVOID", 5.0
            # Emergency: opposite vehicle came close, cancel avoid, return safely
            if opp_ahead_close(car_x, 32) and car_x < return_x - 12:
                print(f"[{car_x:.0f}m] TRAFFIC CLOSE - cancel AVOID, return to ego lane")
                target_y, avoiding = LANE_EGO, False
                state, forward = "SLOW_OVER", 3.3
            elif car_x > return_x:
                target_y, avoiding = LANE_EGO, False
                print(f"[{car_x:.0f}m] Clear - return to ego lane")
        elif closest and dist < 35 and abs(pothole_dy) < 1.6:
            if dist > 28:
                state, forward = "CAUTION", 6.0
            elif yolo_detected and yolo_conf > 0.65 and opposite_free(car_x):
                state, forward = "AVOID", 5.0
                target_y, avoiding, return_x = LANE_OPP, True, closest["x"] + 12
                print(f"[{car_x:.0f}m] REAL POTHOLE YOLO:{yolo_conf:.2f} - AVOID")
            elif not yolo_detected:
                state, forward = "STAIN_IGNORE", 7.0
                target_y = LANE_EGO
                print(f"[{car_x:.0f}m] STAIN YOLO:False - NO AVOID")
            else:
                state, forward = "SLOW_OVER", 3.3
                target_y = LANE_EGO
                print(f"[{car_x:.0f}m] POTHOLE but vehicle coming - SLOW OVER")

        lateral = 2.0 if target_y - car_y > 0.3 else -2.0 if target_y - car_y < -0.3 else 0
        car_x += forward * DT
        car_y += lateral * DT
        ego.set_transform(carla.Transform(carla.Location(x=car_x, y=car_y, z=0.5), carla.Rotation(yaw=0)))
        if step % 2 == 0:
            spectator.set_transform(carla.Transform(
                carla.Location(x=car_x-10, y=9, z=5), carla.Rotation(pitch=-18, yaw=-35)))

        for i, v in enumerate(opp_actors):
            # Opposite vehicle brakes if ego is in its lane close ahead. No collision.
            ego_in_opp_lane = car_y < 0
            gap = opp_x[i] - car_x
            opp_speed = 0.0 if (ego_in_opp_lane and 0 < gap < 28) else opp_speeds[i]
            opp_x[i] -= opp_speed * DT
            v.set_transform(carla.Transform(carla.Location(x=opp_x[i], y=-1.5, z=0.5), carla.Rotation(yaw=180)))

        if step % 20 == 0:
            print(f"[{car_x:.0f}m] {state} Dist:{dist:.1f}m Speed:{forward*3.6:.0f}km/h YOLO:{yolo_detected} Conf:{yolo_conf:.2f}")
            rows.append([round(car_x,1), state, round(dist,1), round(forward*3.6,1), yolo_detected, round(yolo_conf,2)])
        time.sleep(DT)
        if car_x > 480: break
finally:
    with open("result_kerala_yolo.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["x_m","state","dist_m","speed_kmh","yolo_detected","yolo_conf"]); w.writerows(rows)
    cv2.destroyAllWindows()
    for a in reversed(actors):
        try: a.destroy()
        except: pass
    print("[DONE] result_kerala_yolo.csv saved")
