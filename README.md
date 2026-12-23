# Drape

Point your phone at a room. Drape works out how far away everything is, lays a live mesh over it, and lets you put
things in it: an armchair that stands on your floor, a window on your wall, a ball that bounces off your sofa.
It runs in the browser. There is nothing to install, and the video never leaves the phone.

**Open it: https://tjdin.github.io/drape/**

![The sample room with its mesh, depth map and a few items](img/shot.jpg)

## Using it

1. Tap **Open the camera** and allow the camera (and motion, on iPhone).
2. Move slowly from side to side. The mesh grows over what the camera sees.
3. Tap something in the tray and it lands in the ring, or drag it out of the tray to where you want it.
4. Drag an item to move it. Pinch and twist to resize and turn it.

The four views show the same scan: **Camera** (items only), **Mesh**, **Depth** (colour by distance, a line every
metre) and **Model** (the scan from outside). The menu has a dimmer for the room, saving the scan as a `.glb` file,
adding your own `.glb` model, and on iPhone a table-top miniature in Apple's AR viewer.

## What it runs on

| | |
|---|---|
| iPhone, iPad | iOS 26 or newer is best. Older ones use the slower mode. |
| Android | Chrome |
| Computers | Chrome, Edge, Safari. Without a camera, use the sample room. |

Browsers without WebGPU fall back to the processor: same features, fewer depth maps per second.

## How it works

iPhones don't offer AR to web pages, and this app needs nothing they'd have to offer. Everything is worked out from
the plain camera picture and the motion sensors.

| Step | File |
|---|---|
| Depth: a neural network (Depth Anything V2 Small) written directly as GPU shaders | `js/depth-gpu.js` |
| The same network for the processor, in C compiled to WebAssembly | `js/cpu-engine.js`, `tools/kernels.c` |
| Where the phone is: follows corners and edges, corrects the past as it learns more, finds itself again after a cover-up, measures the camera's focal length | `js/tracker.js`, `js/bundle.js` |
| The room: depth maps blended into 5 cm cells, then turned into a mesh of squares | `js/mapper.js`, `js/map-worker.js` |
| The picture: mesh, relief map, items, soft shadows, lamplight on real walls, items hidden by real things | `js/stage.js` |
| The things in the tray, built from code | `js/items.js` |
| Buttons, fingers, views | `js/app.js` |

One camera can't tell a doll's house from a house. Drape guesses the size from how rooms usually look, so an item can
come out a quarter too big or too small, sometimes more. Pinch it to size.

## Running it yourself

It is plain HTML, CSS and JavaScript with no build step. Serve the folder and open it:

    python3 -m http.server 8000

Phones only allow the camera on `https://` pages, so to try a changed copy on a phone, push it to GitHub Pages.
Add `?depth=cpu` to the address to force the slower mode.

`tools/pack_weights.py` makes the model file and `tools/kernels.c` says how to compile the WebAssembly part.

## Made with

- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) Small, Apache 2.0, 8-bit copy in `model/`
- [three.js](https://threejs.org), MIT, in `vendor/three/`
- [Jost](https://github.com/indestructible-type/Jost) by Owen Earl, SIL Open Font License, in `vendor/fonts/`

The sample room is a computer-made scene, so nobody's home is in here.
