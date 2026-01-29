# YOLO World Zero-Shot Object Detection

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)

A simple Python sample demonstrating zero-shot object detection using YOLOv8-World.
Detect any object by specifying text prompts without training.

## Prerequisites

- Python 3.8 or higher
- [uv](https://github.com/astral-sh/uv) - Fast Python package installer

## Installation

1. Clone this repository:
```bash
git clone https://github.com/R-Tatara/yolo-world-sample.git
cd yolo-world-sample
```

2. Install dependencies using uv:
```bash
uv sync
```

## Usage

Run the detection script:
```bash
uv run python main.py
```

## How It Works

1. Loads YOLOv8-World model (downloads automatically on first run)
2. Performs zero-shot object detection based on text prompts
3. Draws bounding boxes on detected objects
4. Saves and displays the result

## License

MIT