# iterator

## Overview

Finds image files and reads them one at a time as containers.

## Components

| Component | Description |
|-----------|-------------|
| [core.py](./core.py) | `ImageIterator`: lists image files from files and directories, and streams them as containers, skipping and recording unreadable files. |
| [skipped_file.py](./skipped_file.py) | `SkippedImageFile`: a file `ImageIterator` skipped, and why. |
