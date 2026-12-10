# YOLOE Camera Analyser

A small Windows desktop app (Python + Tkinter). Press one button and it takes a photo
with the laptop camera, asks [YOLOE](https://docs.ultralytics.com/models/yoloe/) to find
the visual features you ticked, and shows the annotated photo in a viewer, with a table
of what it found and where in the photo each thing is.

YOLOE is an *open-vocabulary* detector: it is not limited to a fixed list of classes.
You describe what to look for in words ("person", "glasses", "red mug") and it outlines
whatever matches.

## What it does

- **Take Photo & Analyse** (or `F5`) takes a photo, analyses it and shows the result,
  with a box, a coloured mask and a label on everything it found, and a numbered cross
  at the centre of each box.
- **What to look for** is a list of tick boxes. Type your own features into
  *Add your own* (several at once if you separate them with commas). Right-click a
  feature to remove it from the list.
- **Everything YOLOE can name by itself** ignores the list and lets YOLOE label whatever
  it recognises from its own vocabulary of about 4,600 names. Expect more finds, and more
  odd ones.
- **Detections**, under the photo, has one row for each object found: its number, what it
  is, how confident YOLOE is, and where the centre of its box is, in pixels. The numbers
  match the crosses in the photo and the colour squares match the boxes.
- **Min. confidence**, **Boxes**, **Masks**, **Labels**, **Centres** and **Original
  photo** change the picture instantly; none of them needs a new analysis.
- **Re-analyse** runs YOLOE again on the photo already on screen, after you change the
  ticked features or the model.
- **Open Image…** (`Ctrl+O`) analyses a picture file instead of the camera.
  **Save Result…** (`Ctrl+S`) saves what the viewer is showing.

The list, the ticks and the options are remembered between runs in `settings.json`.

## Setting up

You need Windows, Python 3.12 and Git (pip uses Git to fetch one package).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

This installs PyTorch (CPU version) and Ultralytics, about 1.1 GB in `.venv`. No graphics
card is needed. Developed and tested on Windows 11 with Python 3.12 and Ultralytics
8.4.231.

## Running

Double-click **`run.bat`**, or from a terminal:

```powershell
.venv\Scripts\python.exe yoloe_app.py
```

For a Desktop shortcut with the app's icon, run this once:

```powershell
.venv\Scripts\python.exe tools\create_shortcut.py
```

The shortcut stores full paths, so run it again if you move or rename the project folder.
However it is started, the app shows up on the taskbar under its own name and icon rather
than as "Python".

The first start downloads about 320 MB into `models/`: the YOLOE model (76 MB) and the
text encoder that turns your words into something YOLOE can search for (242 MB). The
status bar says so while it happens. Using *Everything* mode for the first time downloads
another 90 MB. After that the app works offline.

On a laptop without a graphics card (Ryzen 7 7735HS) the window appears in a second or
two, YOLOE is ready five to ten seconds after launch, and a photo goes from button press
to annotated result in three to five seconds. One second of that is deliberate: the camera
needs it to settle its exposure. You can press the button before YOLOE is ready; the photo
is taken straight away and analysed as soon as loading finishes.

## Getting better results

- **Nothing found?** Slide *Min. confidence* down. Open-vocabulary scores are often low
  for things that are small or half hidden.
- **Use plain nouns.** "cup", "mobile phone" and "picture frame" work better than long
  descriptions. Short phrases such as "red car" can work.
- **Each object gets one label**: the ticked feature that fits it best. With both
  "person" and "man" ticked, the people in the sample picture are all labelled "person"
  and "man" finds nothing; "man" ticked alone finds two of them. Untick near-synonyms you
  do not want.
- **Pick a bigger model** under *Options* if things are missed, a smaller one if it feels
  slow. Each size is downloaded the first time it is chosen.

| Model | Download | One analysis on the laptop above |
| --- | --- | --- |
| Nano | 11 MB | 0.06 s |
| Small | 30 MB | 0.09 s |
| Medium | 67 MB | 0.24 s |
| Large (default) | 76 MB | 0.32 s |
| Extra large | 164 MB | 0.62 s |

The first analysis after changing the ticked features takes about half a second longer.

## Reading the box centres

*Centre x* and *Centre y* give the middle of each object's box.

- **They are pixels of the photo, not of the screen.** The viewer shrinks or enlarges the
  photo to fit the window. The line above the table gives the photo's real size, for
  example 1920 × 1080.
- **They are measured from the photo's top-left corner**: x runs to the right, y runs
  down. In a 1920 × 1080 photo the middle is x 960, y 540.
- **Objects are numbered from the most confident.** Moving *Min. confidence* does not
  renumber them: raising it only drops the highest numbers.
- **The middle of the box is not always on the object.** A box is the smallest upright
  rectangle round the object, so for a person at the edge of the picture, or anything
  L-shaped, its middle can land beside them.

YOLOE supplies these positions itself, to a fraction of a pixel; the table rounds them to
whole pixels.

## If something goes wrong

- **"Camera 0 could not be opened"**: another app (Teams, Zoom, Camera) may be using it,
  or Windows is blocking it: *Settings › Privacy & security › Camera › Let desktop apps
  access your camera*. On a PC with several cameras, try another number in *Camera*.
- **The photo is black**: the camera's privacy shutter is probably closed. The status bar
  points this out.
- **Started with `run.bat` and nothing seems to happen**: there is no console in that
  mode, so messages go to `yoloe_app.log` next to the app.

## How it is built

| File | What it holds |
| --- | --- |
| `yoloe_app.py` | The window: viewer, feature list, options, detections table. |
| `detector.py` | The YOLOE wrapper: loads models, sets the features, runs the analysis, and lists each object found with the centre of its box. |
| `camera.py` | Takes one photo with OpenCV. |
| `windows_shell.py` | Gives the window its own taskbar button and writes shortcut files. |
| `yoloe_app.ico` | The icon: a camera lens inside the corners of a detection box. |
| `run.bat` | Starts the app without a console window. |
| `tools/create_shortcut.py` | Puts a shortcut to the app on the Desktop. |
| `tools/make_icon.py` | Draws `yoloe_app.ico`. Edit and re-run it to change the icon. |
| `tests/smoke_test.py` | Operates the real app end to end and checks the results. |
| `requirements.txt` | What to install. |

Three ideas carry most of the design:

1. **The window never waits.** Taking the photo and running YOLOE happen on a worker
   thread, which sends its results back through a queue. Tkinter is only ever touched
   from its own thread.
2. **YOLOE runs once per photo, at a very low confidence (5%).** Every detection is kept,
   and the confidence slider and the *Show* boxes just filter and redraw them. That is why
   they respond instantly.
3. **The ticked features are the prompts.** Their names are turned into embeddings by a
   text encoder and handed to YOLOE, which then looks only for those. Changing the ticks
   means a new run, which is what *Re-analyse* is for.

Not kept in git (see `.gitignore`): `.venv/`, `models/`, `settings.json`, `yoloe_app.log`,
and every photo. This repository is public, and photos from a laptop camera are personal.

## Testing

```powershell
.venv\Scripts\python.exe tests\smoke_test.py              # everything, including the camera
.venv\Scripts\python.exe tests\smoke_test.py --no-camera  # skip the camera steps
```

The app window opens and operates itself for about twenty seconds: it analyses a sample
picture, moves the controls, takes a real photo, saves a result and tries a camera that
does not exist. It also checks that every centre is the exact middle of its box and has
a cross drawn on it, checks the icon and the taskbar identity, and writes a test
shortcut. It prints PASS or FAIL for each check and puts a report, screenshots and that
shortcut in a temporary folder. It does not touch your `settings.json` or your Desktop.

## Credits

Detection is done by [Ultralytics](https://github.com/ultralytics/ultralytics) YOLOE-26,
which is licensed under AGPL-3.0.
