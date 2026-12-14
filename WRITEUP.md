# hot air

*hot air* makes speech visible. Every word we say pushes a small cloud of warm breath into the room: a whisper, a laugh, or a complaint. That air is invisible, but it's there, and it has a shape. This project films that air with three cameras and rebuilds it as a moving 3D volume you can look around.

![Left, centre and right camera views of the air while speaking](images/three_cameras.jpg)

## How it works

The project uses background-oriented schlieren (BOS). Warm air is slightly less dense than the air around it, so it bends light very slightly, like the mirage above a desert road. If a camera looks through that air at a printed field of random dots, the dots behind the breath appear to wiggle.

The wiggle is tiny. Breath is only 10–15 °C (50-59 °F) warmer than the room, and it moves the dots by about around 0.2 pixels. Since the pixel shift is minute, the setup is built around sensitivity:

- Long lenses (two Canon R6 IIs at ~100 mm, one Canon R50 at 210 mm): because the shift grows with focal length. A first attempt with a 50 mm lens failed.
- Fine random-dot backgrounds, generated so each dot lands at 2–5 pixels on that camera's sensor, and printed up to 1.5 m wide on an Epson SureColor P9000.
- 4K video and a cold garage (about 5 °C or 41 °F), so the breath is warmer relative to the room and bends light more.

![The rig in the garage](images/setup.jpeg)

To capture the air density changes, each frame is compared with an empty shot of the board. Dense optical flow (OpenCV's DIS) measures how far every small patch of dots moved. The camera's own shake is subtracted, and the speaker is masked out. The sensor noise is all that remains and is about 0.02–0.04 px, so breath at 0.2 Δpx stands well above it.

![Camera view next to the measured air](images/camera_vs_air.jpg)
*Left: what the camera sees. Right: the same frame after measuring how far each dot moved.*

## Tomography (2D view to 3D Cloud)

One camera only sees the air flattened into a 2D picture. To get depth, three cameras look at the speaker from directions 48–57° apart, so their lines of sight cross at the speaker.

#### Calibration.
A laptop showing a ChArUco pattern (a checkerboard with coded markers) was seen from all cameras. OpenCV finds its corners in each frame, and a bundle adjustment solves every camera's position, angle and zoom together. Detected corners land within 1–3 px of where the model predicts. The laptop was then held flat against each dot board to locate the boards in the room. The cameras were started by hand, so a clap and the speech audio line them up.

![Calibration corners found by each camera](images/calibration.jpg)

#### Fitting and training.
The 3D field starts empty. The model then predicts how far every dot (3D voxel) should move in each camera if the warm air were shaped a certain way and then corrects itself using the 2D videos as the baseline (ray marched to the camera view). The training runs on a desktop with two AMD Radeon Pro W7900 GPUs. Where breath is strongest, the predictions match the measurements with a correlation of 0.75–0.92. The the Python and PyTorch model fitting was created by Claude Code. I guided the model architecture and training on the physical hardware.

![Measured dot shifts and how well the fit matches](images/fitting.jpg)
*Measured sideways (dx) and vertical (dy) shifts for the center camera, and how closely the 3D field predicts each camera.*

The result is a temperature field over time: how much warmer than the room the air is at every point, about 12 times a second.

![3D volume of warm air](images/volume.jpg)

*The rebuilt warm air around me. Most of the haze is the body's own warmth which was hard to filter out.*

## How it's shown

- 2D series: side-by-side videos of what each camera recorded and the air for each type of speech.
- Anaglyph: the volumes rendered from two eye positions in red and cyan viewed with paper glasses.
- Looking Glass: a light-field display that shows the volume from many angles at once, so you can look around the breath without glasses.
- Website: an interactive walkthrough at [mano.raje.sh/hot-air/breath](https://mano.raje.sh/hot-air/breath)

## What I learned

The hardest part was the setup and fixturing (a common BCSA problem). Breath at room temperature is at the edge of what BOS can reasonably detect with my setup. Only the combination of long lenses, large sensors, specific prints, studio lighting and an uncomfortably cold room got it above the noise. I tried a retroreflective shadowgraph which worked very well for a lighter flame but couldn't see breath.

Three cameras give the overall shape and motion of a cloud, but not the fine wisps. More cameras spread around the speaker and larger backgrounds are the logical next steps. Giving the 3D neural field knowledge of how air moves through a volume (i.e. a physics prior) with a simulation can also help improve filling in gaps that the cameras missed.

## Why does it matter? 
We think of speech as immaterial: sound that vanishes the moment it's spoken. To our senses, it is. However, every word also leaves the body as warm air that lingers in the room around us. hot air makes that physical record visible and reveals how a whisper or an outburst looks in our 3D space. The projects asks what the shape of a word may indict about what we truly feel.

Code: [github.com/manorajesh/hotair](https://github.com/manorajesh/hotair)
