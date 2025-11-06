# Bubble Counter - Unique Bubble Detection with Merge/Split Tracking

A computer vision application that counts unique bubbles in videos, handling merge and split events using union-find data structures.

## Features

- **Robust Segmentation**: Background subtraction with Otsu thresholding
- **Multi-Object Tracking**: Hungarian algorithm for optimal track matching
- **Merge Detection**: Automatically detects when multiple bubbles merge into one
- **Split Detection**: Tracks when a bubble splits into multiple bubbles
- **Unique Counting**: Counts total unique bubbles across entire video using union-find
- **Progress Tracking**: Real-time progress indicators for long videos
- **Comprehensive Output**: CSV with per-frame data and final summary

## Setup

1. Create virtual environment:
   ```bash
   python -m venv .venv
   ```

2. Activate virtual environment:
   - Windows PowerShell: `.venv\Scripts\Activate.ps1`
   - macOS/Linux: `source .venv/bin/activate`

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Basic Usage
```bash
python -m src.main --video data/input/your_video.mp4
```

### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--video` | str | **required** | Path to input video file |
| `--invert` | int | 0 | Set to 1 if bubbles are dark on light background |
| `--out` | str | "data/output" | Output directory for results |
| `--save_annot` | int | 1 | Save annotated video (0 or 1) |
| `--dist_gate` | float | 50.0 | Maximum distance for track matching (pixels) |
| `--iou_gate` | float | 0.15 | Minimum IoU for merge/split detection |
| `--min_area` | int | 20 | Minimum area (pixels) for a segment to be considered a bubble |
| `--show_progress` | int | 1 | Show progress updates (0 or 1) |

### Example Commands

Count bubbles in a video:
```bash
python -m src.main --video data/input/bubbles.mp4
```

For dark bubbles on light background:
```bash
python -m src.main --video data/input/bubbles.mp4 --invert 1
```

For faster-moving bubbles:
```bash
python -m src.main --video data/input/bubbles.mp4 --dist_gate 80
```

For better merge detection:
```bash
python -m src.main --video data/input/bubbles.mp4 --iou_gate 0.12
```

## Output

The application generates two output files:

### 1. `counts.csv`
Per-frame data with:
- Frame number
- Number of segments detected in that frame
- Number of unique bubbles (clusters) at that frame
- Merge/split events

**Summary section** (at the end):
- Total frames processed
- **Total unique bubbles detected** (main result)
- Bubbles alive at end of video

### 2. `annotated.mp4` (optional)
Annotated video showing:
- Green contours around detected bubbles
- Blue dots at bubble centroids
- Track IDs (T) and Cluster IDs (C)
- Current unique bubble count

## How It Works

1. **Segmentation**: Each frame is processed using background subtraction and morphological operations to isolate bubbles
2. **Tracking**: The Hungarian algorithm matches bubbles across frames based on IoU, distance, and area
3. **Merge/Split Handling**: Union-find data structure groups tracks that have merged or split
4. **Unique Counting**: Final count represents all unique bubble clusters that have ever appeared

## Tips

- **Dark bubbles**: Use `--invert 1` if bubbles are darker than background
- **Fast motion**: Increase `--dist_gate` (e.g., 80-100) if bubbles move quickly
- **Missed merges**: Decrease `--iou_gate` (e.g., 0.10-0.12) for better merge detection
- **Noise filtering**: Increase `--min_area` to filter out small noise (e.g., 30-50)


