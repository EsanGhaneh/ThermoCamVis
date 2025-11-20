from pathlib import Path  # Work with filesystem paths using pathlib.

import imageio.v2 as imageio  # Read PNG frames as numpy arrays.
import matplotlib.pyplot as plt  # Plot each frame in 2D.

RAW_DIR = Path(r"D:\1_PhD_projects\9_khansarisGroup\termoghraphyData\RawData")  # Dataset location.


def _iter_frames():
    files = sorted(
        (p for p in RAW_DIR.iterdir() if p.is_file() and p.name.isdigit()),  # Keep numeric filenames only.
        key=lambda p: int(p.name),  # Sort numerically instead of lexicographically.
    )
    if not files:
        raise FileNotFoundError(f"No numeric frames found in {RAW_DIR}")  # Fail fast when folder is empty.
    return files  # Return the ordered list of frame paths.


def main():
    frames = _iter_frames()  # Gather all frame files once.
    print(f"Found {len(frames)} frames in {RAW_DIR}")  # Log how many frames we will plot.
    plt.close("all")  # Ensure no stale figures remain from previous runs.

    for idx, path in enumerate(frames):  # Loop over every frame in order.
        if idx % 40 != 0:
            continue  # Skip intermediate frames; keep every 10th frame.
        frame = imageio.imread(path)  # Load the temperature matrix.
        plt.figure()  # Create a new figure for each plotted frame.
        plt.imshow(frame, cmap="inferno")  # Display the 2D temperature map.
        plt.colorbar(label="Temperature (a.u.)")  # Add color scale for reference.
        plt.title(f"Frame {path.name}")  # Title identifies the frame number.
        plt.xlabel("X pixel")  # Label x-axis.
        plt.ylabel("Y pixel")  # Label y-axis.

    plt.show()  # Render every accumulated figure to the screen.


def close_plots_and_exit(message: str = "Plotting stopped by user.") -> None:
    """Close every open figure and end the program."""
    plt.close("all")  # Close anything currently displayed.
    raise SystemExit(message)  # Abort execution immediately with a message.


if __name__ == "__main__":
    try:
        main()  # Entrypoint when running as a script.
    except KeyboardInterrupt:
        close_plots_and_exit()  # Gracefully handle Ctrl+C by closing figures.
