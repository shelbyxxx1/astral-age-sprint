import os
import shutil


def main():
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "entry.png")
    source_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keyframes.jpg")
    shutil.copyfile(source_path, output_path)
    print(output_path)


if __name__ == "__main__":
    main()
