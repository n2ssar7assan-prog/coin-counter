"""Tkinter desktop interface for the coin counter.

Tkinter ships with Python, so the GUI adds no dependency and works on a clean
Windows 11 install.  Run it with:

    python app.py
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from src import pipeline
from team_members.member_5_counting_evaluation.visualization import visualization

METHOD_HELP = {
    "contour": "Course method: threshold, morphology, contours, distance-transform split",
    "blob": "Week 11A method: multi-scale Laplacian-of-Gaussian blobs (scikit-image)",
    "hough": "Hough circle transform (not covered in the course sections)",
}
THRESHOLD_HELP = {
    "otsu": "Otsu: one automatic global threshold",
    "adaptive": "Adaptive Gaussian: a local threshold per pixel",
}


class CoinCounterApp:
    """The window: pick an image, run a method, look at the result, save it."""

    def __init__(self, root):
        self.root = root
        self.root.title("Coin Detection and Counting System")
        self.root.geometry("1180x760")
        self.root.minsize(900, 600)

        self.image_path = None
        self.image = None
        self.result = None
        self.original_photo = None
        self.processed_photo = None

        self._build_widgets()

    # ------------------------------------------------------------------ UI
    def _build_widgets(self):
        style = ttk.Style()
        style.configure("Count.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Hint.TLabel", foreground="#555555")

        toolbar = ttk.Frame(self.root, padding=(10, 8))
        toolbar.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(toolbar, text="Open image...", command=self.open_image).pack(side=tk.LEFT)

        ttk.Label(toolbar, text="Method:").pack(side=tk.LEFT, padx=(16, 4))
        self.method_var = tk.StringVar(value="contour")
        method_box = ttk.Combobox(toolbar, textvariable=self.method_var, width=10, state="readonly",
                                  values=list(pipeline.METHODS))
        method_box.pack(side=tk.LEFT)
        method_box.bind("<<ComboboxSelected>>", lambda _event: self._update_hint())

        ttk.Label(toolbar, text="Threshold:").pack(side=tk.LEFT, padx=(16, 4))
        self.threshold_var = tk.StringVar(value="otsu")
        threshold_box = ttk.Combobox(toolbar, textvariable=self.threshold_var, width=10,
                                     state="readonly", values=["otsu", "adaptive", "fixed"])
        threshold_box.pack(side=tk.LEFT)

        ttk.Button(toolbar, text="Detect coins", command=self.detect).pack(side=tk.LEFT, padx=(16, 4))
        ttk.Button(toolbar, text="Save result...", command=self.save_result).pack(side=tk.LEFT)

        self.count_label = ttk.Label(toolbar, text="Coins: -", style="Count.TLabel")
        self.count_label.pack(side=tk.RIGHT)

        self.hint_label = ttk.Label(self.root, text=METHOD_HELP["contour"], style="Hint.TLabel",
                                    padding=(12, 0))
        self.hint_label.pack(side=tk.TOP, fill=tk.X)

        canvas_frame = ttk.Frame(self.root, padding=8)
        canvas_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.columnconfigure(1, weight=1)
        canvas_frame.rowconfigure(1, weight=1)

        ttk.Label(canvas_frame, text="Original", font=("Segoe UI", 10, "bold")).grid(row=0, column=0)
        ttk.Label(canvas_frame, text="Detected coins", font=("Segoe UI", 10, "bold")).grid(row=0, column=1)

        self.original_canvas = tk.Canvas(canvas_frame, background="#1e1e1e", highlightthickness=0)
        self.original_canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 4), pady=4)
        self.processed_canvas = tk.Canvas(canvas_frame, background="#1e1e1e", highlightthickness=0)
        self.processed_canvas.grid(row=1, column=1, sticky="nsew", padx=(4, 0), pady=4)
        self.original_canvas.bind("<Configure>", lambda _event: self._redraw())
        self.processed_canvas.bind("<Configure>", lambda _event: self._redraw())

        self.status = ttk.Label(self.root, text="Open an image to start.", padding=(12, 6),
                                relief=tk.SUNKEN, anchor=tk.W)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def _update_hint(self):
        self.hint_label.configure(text=METHOD_HELP.get(self.method_var.get(), ""))

    # ------------------------------------------------------------- actions
    def open_image(self):
        path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All files", "*.*")],
            initialdir=str(Path(__file__).resolve().parent / "test_images"),
        )
        if not path:
            return
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            messagebox.showerror("Cannot open image",
                                 f"{Path(path).name} could not be read.\n"
                                 "Supported formats: JPG, JPEG, PNG, BMP, TIF, TIFF.")
            return
        self.image_path = Path(path)
        self.image = image
        self.result = None
        self.count_label.configure(text="Coins: -")
        self.status.configure(text=f"Loaded {self.image_path.name}  "
                                   f"({image.shape[1]}x{image.shape[0]} pixels)")
        self._redraw()

    def detect(self):
        if self.image is None:
            messagebox.showinfo("No image", "Open an image first.")
            return
        params = pipeline.Params(threshold_method=self.threshold_var.get())
        method = self.method_var.get()
        try:
            self.result = pipeline.count_coins(self.image, method=method, params=params)
        except Exception as error:  # keep the window alive on any failure
            messagebox.showerror("Detection failed", str(error))
            return
        self.count_label.configure(text=f"Coins: {self.result.count}")
        self.status.configure(
            text=f"{method} method on {self.image_path.name}: {self.result.count} coin(s) detected"
        )
        self._redraw()

    def save_result(self):
        if self.result is None:
            messagebox.showinfo("Nothing to save", "Run a detection first.")
            return
        default_name = f"{self.image_path.stem}_{self.method_var.get()}.png"
        path = filedialog.asksaveasfilename(
            title="Save the annotated image", defaultextension=".png",
            initialfile=default_name, initialdir=str(Path(__file__).resolve().parent / "output_images"),
            filetypes=[("PNG image", "*.png"), ("JPEG image", "*.jpg")],
        )
        if not path:
            return
        overlay = self._overlay()
        if not cv2.imwrite(path, overlay):
            messagebox.showerror("Save failed", f"Could not write {path}")
            return
        self.status.configure(text=f"Saved {path}")

    # ------------------------------------------------------------- drawing
    def _overlay(self):
        return visualization.draw_detections(
            self.image, self.result.detections, count=self.result.count,
            method_label=self.method_var.get(),
        )

    def _redraw(self):
        if self.image is None:
            return
        right = self._overlay() if self.result is not None else self.image
        self.original_photo = self._to_photo(self.image, self.original_canvas)
        self.processed_photo = self._to_photo(right, self.processed_canvas)
        self._place(self.original_canvas, self.original_photo)
        self._place(self.processed_canvas, self.processed_photo)

    def _to_photo(self, image, canvas):
        """Convert a BGR array to a Tk photo, scaled to fit the canvas.

        cv2.imencode + tk.PhotoImage(data=...) displays PNG bytes without
        needing Pillow, which keeps the dependency list short.
        """
        width = max(64, canvas.winfo_width() - 8)
        height = max(64, canvas.winfo_height() - 8)
        scale = min(width / image.shape[1], height / image.shape[0], 1.0)
        target = (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale)))
        resized = cv2.resize(image, target, interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".png", resized)
        if not ok:
            raise RuntimeError("Could not encode the image for display")
        return tk.PhotoImage(data=buffer.tobytes())

    @staticmethod
    def _place(canvas, photo):
        canvas.delete("all")
        canvas.create_image(canvas.winfo_width() // 2, canvas.winfo_height() // 2,
                            image=photo, anchor=tk.CENTER)


def main():
    root = tk.Tk()
    CoinCounterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
