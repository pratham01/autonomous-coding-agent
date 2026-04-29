"""
Media Tools - Local image, audio, and video generation/manipulation tools.

Provides capabilities for the agent to create and process media using local tools
(Pillow, matplotlib, ffmpeg, wave, pydub where available).
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
import logging
import subprocess
import textwrap
import json
import os
import re

logger = logging.getLogger(__name__)


class MediaTools:
    """Media generation and manipulation tools."""

    def __init__(self, workspace_root: str = "./workspace"):
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self._ffmpeg_available = self._check_ffmpeg()

    def _resolve(self, relative_path: str) -> Path:
        safe = relative_path.strip().lstrip("/")
        safe = re.sub(r"\.\.+", "", safe)
        return self.workspace_root / safe

    def _check_ffmpeg(self) -> bool:
        try:
            result = subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return result.returncode == 0
        except Exception:
            return False

    def generate_image(
        self,
        file_path: str,
        width: int = 512,
        height: int = 512,
        background_color: str = "#ffffff",
        text: str = "",
        text_color: str = "#000000",
        shapes: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Generate an image using Pillow. Supports text, rectangles, ellipses, lines."""
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            return {
                "success": False,
                "error": "Pillow is not installed. Install it with: pip install Pillow",
            }

        try:
            full_path = self._resolve(file_path)
            full_path.parent.mkdir(parents=True, exist_ok=True)

            img = Image.new("RGB", (width, height), background_color)
            draw = ImageDraw.Draw(img)

            # Draw shapes if provided
            if shapes:
                for shape in shapes:
                    stype = shape.get("type", "rectangle")
                    color = shape.get("color", "#000000")
                    coords = shape.get("coords", [0, 0, 100, 100])
                    if stype == "rectangle":
                        draw.rectangle(coords, fill=color, outline=shape.get("outline"))
                    elif stype == "ellipse":
                        draw.ellipse(coords, fill=color, outline=shape.get("outline"))
                    elif stype == "line":
                        draw.line(coords, fill=color, width=shape.get("width", 1))

            # Draw text
            if text:
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", shape.get("size", 24) if shapes else 24)
                except Exception:
                    font = ImageFont.load_default()
                # Wrap text to fit width
                wrap_width = max(1, width // (font.getbbox("A")[2] if hasattr(font, "getbbox") else 8))
                wrapped = textwrap.fill(text, width=wrap_width)
                draw.text((10, 10), wrapped, fill=text_color, font=font)

            img.save(str(full_path))
            return {
                "success": True,
                "path": str(full_path),
                "width": width,
                "height": height,
            }
        except Exception as e:
            logger.error(f"Error generating image: {e}")
            return {"success": False, "error": str(e)}

    def generate_chart(
        self,
        file_path: str,
        chart_type: str = "bar",
        data: Optional[Dict[str, List[float]]] = None,
        title: str = "Chart",
        xlabel: str = "X",
        ylabel: str = "Y",
    ) -> Dict[str, Any]:
        """Generate a chart/image using matplotlib."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return {
                "success": False,
                "error": "matplotlib is not installed. Install it with: pip install matplotlib",
            }

        try:
            full_path = self._resolve(file_path)
            full_path.parent.mkdir(parents=True, exist_ok=True)

            fig, ax = plt.subplots()
            if data:
                for label, values in data.items():
                    if chart_type == "bar":
                        ax.bar(range(len(values)), values, label=label)
                    elif chart_type == "line":
                        ax.plot(values, label=label)
                    elif chart_type == "scatter":
                        ax.scatter(range(len(values)), values, label=label)

            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            if data and len(data) > 1:
                ax.legend()

            fig.savefig(str(full_path))
            plt.close(fig)
            return {
                "success": True,
                "path": str(full_path),
                "chart_type": chart_type,
            }
        except Exception as e:
            logger.error(f"Error generating chart: {e}")
            return {"success": False, "error": str(e)}

    def generate_audio(
        self,
        file_path: str,
        duration: float = 3.0,
        frequency: float = 440.0,
        sample_rate: int = 44100,
        waveform: str = "sine",
    ) -> Dict[str, Any]:
        """Generate a simple audio file (WAV) using the wave module."""
        try:
            import wave
            import struct
            import math
        except ImportError:
            return {"success": False, "error": "wave/struct/math modules are required"}

        try:
            full_path = self._resolve(file_path)
            full_path.parent.mkdir(parents=True, exist_ok=True)

            n_samples = int(sample_rate * duration)
            amplitude = 32767 * 0.5  # 50% volume

            with wave.open(str(full_path), "w") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sample_rate)
                for i in range(n_samples):
                    t = i / sample_rate
                    if waveform == "sine":
                        sample = amplitude * math.sin(2 * math.pi * frequency * t)
                    elif waveform == "square":
                        sample = amplitude * (1 if math.sin(2 * math.pi * frequency * t) >= 0 else -1)
                    elif waveform == "sawtooth":
                        sample = amplitude * (2 * (t * frequency - math.floor(t * frequency + 0.5)))
                    else:
                        sample = amplitude * math.sin(2 * math.pi * frequency * t)
                    w.writeframes(struct.pack("<h", int(sample)))

            return {
                "success": True,
                "path": str(full_path),
                "duration": duration,
                "frequency": frequency,
                "sample_rate": sample_rate,
            }
        except Exception as e:
            logger.error(f"Error generating audio: {e}")
            return {"success": False, "error": str(e)}

    def generate_video_from_images(
        self,
        output_path: str,
        image_pattern: str = "*.png",
        fps: int = 1,
        duration_per_image: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Create a video from a sequence of images using ffmpeg."""
        if not self._ffmpeg_available:
            return {
                "success": False,
                "error": "ffmpeg is not available. Install ffmpeg to use video generation.",
            }

        try:
            full_output = self._resolve(output_path)
            full_output.parent.mkdir(parents=True, exist_ok=True)
            image_dir = self.workspace_root
            pattern = str(image_dir / image_pattern)

            # Find images
            images = sorted(image_dir.glob(image_pattern))
            if not images:
                return {"success": False, "error": f"No images found matching pattern: {image_pattern}"}

            effective_fps = fps
            if duration_per_image:
                effective_fps = int(1.0 / duration_per_image)

            # Use ffmpeg to concat images
            # Build a concat list file
            list_file = self.workspace_root / ".video_concat_list.txt"
            with open(list_file, "w", encoding="utf-8") as f:
                for img in images:
                    f.write(f"file '{img.absolute()}'\n")
                    if duration_per_image:
                        f.write(f"duration {duration_per_image}\n")

            cmd = [
                "ffmpeg",
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(list_file),
                "-vsync", "vfr",
                "-pix_fmt", "yuv420p",
                str(full_output),
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
            )
            # Clean up list file
            try:
                list_file.unlink()
            except Exception:
                pass

            if result.returncode != 0:
                return {"success": False, "error": result.stderr[:500]}

            return {
                "success": True,
                "path": str(full_output),
                "frames": len(images),
                "fps": effective_fps,
            }
        except Exception as e:
            logger.error(f"Error generating video: {e}")
            return {"success": False, "error": str(e)}

    def convert_media(
        self,
        input_path: str,
        output_path: str,
        options: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Convert media files using ffmpeg."""
        if not self._ffmpeg_available:
            return {
                "success": False,
                "error": "ffmpeg is not available. Install ffmpeg to use media conversion.",
            }

        try:
            in_full = self._resolve(input_path)
            out_full = self._resolve(output_path)
            out_full.parent.mkdir(parents=True, exist_ok=True)

            if not in_full.exists():
                return {"success": False, "error": f"Input not found: {input_path}"}

            cmd = ["ffmpeg", "-y", "-i", str(in_full), *(options or []), str(out_full)]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
            )

            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
        except Exception as e:
            logger.error(f"Error converting media: {e}")
            return {"success": False, "error": str(e)}

    def generate_code_visualization(
        self,
        output_path: str,
        visualization_type: str = "matplotlib",
        code: str = "",
    ) -> Dict[str, Any]:
        """Run Python code that generates an image/visualization and save it to output_path."""
        try:
            full_output = self._resolve(output_path)
            full_output.parent.mkdir(parents=True, exist_ok=True)

            # Wrap user code to save to the exact output path
            wrapped = f"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
{code}
plt.savefig({repr(str(full_output))}, bbox_inches='tight')
plt.close()
"""
            result = subprocess.run(
                ["python3", "-c", wrapped],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=str(self.workspace_root),
            )

            if result.returncode != 0:
                return {"success": False, "error": result.stderr[:500]}

            return {
                "success": True,
                "path": str(full_output),
                "stderr": result.stderr if result.stderr else None,
            }
        except Exception as e:
            logger.error(f"Error generating visualization: {e}")
            return {"success": False, "error": str(e)}


def register_media_tools(registry=None, workspace_root: str = "./workspace"):
    """Register media tools with the ToolRegistry."""
    from src.core.tool_registry import get_tool_registry, ToolCategory, ToolParameter

    registry = registry or get_tool_registry()
    mt = MediaTools(workspace_root)

    registry.register_function(
        name="generate_image",
        description="Generate an image file using Pillow (text, shapes, colors).",
        handler=mt.generate_image,
        category=ToolCategory.MEDIA,
        parameters=[
            ToolParameter("file_path", "string", "Output file path (e.g., 'img/hello.png')", required=True),
            ToolParameter("width", "integer", "Image width in pixels", required=False, default=512),
            ToolParameter("height", "integer", "Image height in pixels", required=False, default=512),
            ToolParameter("background_color", "string", "Background hex color", required=False, default="#ffffff"),
            ToolParameter("text", "string", "Text to draw on the image", required=False, default=""),
            ToolParameter("text_color", "string", "Text hex color", required=False, default="#000000"),
            ToolParameter("shapes", "array", "List of shape objects [{type, color, coords}...]", required=False, default=None),
        ],
        source="builtin",
    )

    registry.register_function(
        name="generate_chart",
        description="Generate a chart/bar/line/scatter image using matplotlib.",
        handler=mt.generate_chart,
        category=ToolCategory.MEDIA,
        parameters=[
            ToolParameter("file_path", "string", "Output file path (e.g., 'chart.png')", required=True),
            ToolParameter("chart_type", "string", "bar | line | scatter", required=False, default="bar"),
            ToolParameter("data", "object", 'Data map like {"Label": [1,2,3]}', required=False, default=None),
            ToolParameter("title", "string", "Chart title", required=False, default="Chart"),
            ToolParameter("xlabel", "string", "X-axis label", required=False, default="X"),
            ToolParameter("ylabel", "string", "Y-axis label", required=False, default="Y"),
        ],
        source="builtin",
    )

    registry.register_function(
        name="generate_audio",
        description="Generate a simple WAV audio file (sine/square/sawtooth).",
        handler=mt.generate_audio,
        category=ToolCategory.MEDIA,
        parameters=[
            ToolParameter("file_path", "string", "Output file path (e.g., 'sound.wav')", required=True),
            ToolParameter("duration", "number", "Duration in seconds", required=False, default=3.0),
            ToolParameter("frequency", "number", "Frequency in Hz", required=False, default=440.0),
            ToolParameter("sample_rate", "integer", "Sample rate", required=False, default=44100),
            ToolParameter("waveform", "string", "sine | square | sawtooth", required=False, default="sine"),
        ],
        source="builtin",
    )

    registry.register_function(
        name="generate_video_from_images",
        description="Create a video from a sequence of images using ffmpeg.",
        handler=mt.generate_video_from_images,
        category=ToolCategory.MEDIA,
        parameters=[
            ToolParameter("output_path", "string", "Output video file path", required=True),
            ToolParameter("image_pattern", "string", "Glob pattern for images (e.g., '*.png')", required=False, default="*.png"),
            ToolParameter("fps", "integer", "Frames per second", required=False, default=1),
            ToolParameter("duration_per_image", "number", "Seconds per image (optional, overrides fps)", required=False, default=None),
        ],
        source="builtin",
    )

    registry.register_function(
        name="convert_media",
        description="Convert media formats using ffmpeg (e.g., mp4->gif, wav->mp3).",
        handler=mt.convert_media,
        category=ToolCategory.MEDIA,
        parameters=[
            ToolParameter("input_path", "string", "Input file path", required=True),
            ToolParameter("output_path", "string", "Output file path", required=True),
            ToolParameter("options", "array", "Extra ffmpeg CLI options", required=False, default=None),
        ],
        source="builtin",
    )

    registry.register_function(
        name="generate_code_visualization",
        description="Run Python matplotlib code and save the result to an image file.",
        handler=mt.generate_code_visualization,
        category=ToolCategory.MEDIA,
        parameters=[
            ToolParameter("output_path", "string", "Output image file path", required=True),
            ToolParameter("visualization_type", "string", "Type hint (e.g., matplotlib)", required=False, default="matplotlib"),
            ToolParameter("code", "string", "Python code that uses matplotlib/pyplot", required=True),
        ],
        source="builtin",
    )

    logger.info("Registered media tools (ffmpeg available=%s)", mt._ffmpeg_available)
    return registry
