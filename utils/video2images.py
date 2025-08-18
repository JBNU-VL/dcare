import cv2
import os

def extract_frames(video_path, output_dir):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"total_frames: {total_frames}")
    print(f"res: {frame_width}x{frame_height}")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    frame_index = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_filename = os.path.join(output_dir, f"frame_{frame_index:04d}.png")
        cv2.imwrite(frame_filename, frame)
        frame_index += 1

    cap.release()
    print("Done！")


# for tt in ["02","03","05","07","08","09","10"]:
for tt in ["10"]:
    video_path = "/home/dcare/data/youtube/"+tt+".mp4"
    output_dir = "/home/dcare/data/youtube/youtube_"+tt+"/images"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    extract_frames(video_path, output_dir)
