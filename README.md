# Tennis match analysis

Tracks the players and ball in a tennis video, maps them onto a small top-down court, and measures shots and movement.

This builds on [Abdullah Tarek's tennis_analysis](https://github.com/abdullahtarek/tennis_analysis), which provides the detection, tracking, court keypoints and mini court.

![Output frame](output_videos/screenshot.jpeg)

## What I added

- **Shot placement**: labels each shot as deep or short, cross-court or down the line, in the net or out
- **Landing prediction** (`predict.py`): estimates where the ball will land by fitting a line to its recent positions
- **Charts** (`visualize_tennis_data.py`): shot speed, player speed, placement heatmap, and predicted against actual landing points
- A summary comparing both players at the end of a run

## Run it

Download the [ball detector](https://drive.google.com/file/d/1UZwiG1jkWgce9lNhxJ2L0NVjX1vGM05U/view?usp=sharing) and [court keypoint model](https://drive.google.com/file/d/1QrTOF1ToQ4plsSZbkBs3zOLkVt3MBlta/view?usp=sharing) into `models/`, named `yolo5_last.pt` and `keypoints_model.pth`.

```bash
pip install -r requirements.txt
python main.py
python visualize_tennis_data.py
```

The result is saved to `output_videos/output_video.avi`.

## Limitations

- Player and ball detections are read from saved files in `tracker_stubs/`. To use another video, set `read_from_stub=False` in `main.py`.
- Landing prediction assumes the ball moves in a straight line at constant speed, so it's a rough estimate.
