# NeuralBody

What lies under the skin: soft tissue, muscles that bulge, ribs and lungs that breathe.

Give it a rigged character and how it moves. It works out how hard every joint has to turn, which muscles do that, how the skin rises above them, how the soft parts swing, how the body breathes, and where the skin flushes and sweats. Everything comes from formulas and published measurements. It needs no scan and no anatomy model.

```sh
pip install git+https://github.com/DragonLord1998/NeuralBody
python -m neuralbody.demo            # makes one web page and opens it; add your own .glb if you like
```

```python
import nce                           # neural-character-engine, comes along
from neuralbody.body import Body

character = nce.load("alex.glb")
body = Body(character)
body.step(turns, places, effort, dt)     # J x 3 x 3 and J x 3 in the room; {role: 0..1} from an engine, or None
body.offset                              # n x 3 metres, added to character.file_points before the bones move them
body.values                              # {"blood": -1..1, "sweat": 0..1, "wet": 0..1, "cold": 0..1}, one number for every point
body.wet("neck", 0.8)                    # water; or numbers of points
body.press(points, 20)                   # something presses with 20 kPa: the skin pales, and flushes again when you call it with 0
body.room["air"] = 8                     # degrees C
```

## What works

- [x] **Muscles.** 66 muscles and heads on each side. Torques come from the movement and the weight of 17 parts (Newton and Euler), the floor carries the feet. The muscles share the work with the least sum of squared effort, start faster than they stop, and hold a little against each other. Every muscle keeps its volume, so shorter is thicker; fat above it spreads and hides the bulge. Tendons stand out at wrist, neck, back of the knee and heel.
- [x] **Breathing.** Twelve pairs of ribs on their own axes (pump handle above, bucket handle below), a diaphragm, a belly, two closed lungs. Work leaves an oxygen debt that is paid back while the breath calms down; neck and belly muscles help when it is hard.
- [x] **Circulation.** Heartbeat, two temperatures, blood in the skin of each region, pressed skin, cold, sweat that dries and runs down, water from outside.
- [x] **Soft tissue.** Points 11 mm apart on belly, chest, seat, thighs, upper arms and calves. Every point is a spring that is solved exactly, so nothing can run away, and a small network (24 numbers a point) corrects it from the last three moments of the point and its neighbours. Both learned from a slow, exact simulation, and both run without PyTorch, in Python or in the browser. Tensed muscles make the tissue above them firmer. What lies in front of the ribs and the chest muscle counts as fat and gland, however deep it is: softer, slower, and it hangs by its own weight as far as a snug suit lets it.
- [x] **All of it on an ordinary processor**, with numpy and scipy. PyTorch is only needed for training.

Each part works alone:

```python
from neuralbody.muscles import Muscles            # m.step(turns, places, dt); m.active, m.torque, m.mesh(i)
from neuralbody.breathing import Chest, Breath    # Chest(c).set(cubic_metres); .ribs(), .lungs(), .diaphragm()
from neuralbody.circulation import Circulation    # Circulation(c).step(work, dt).values
from neuralbody.tissue import Tissue              # Tissue(c, use=("belly", "thighs"), softer={"belly": 1.5}).step(matrices, dt)
```

Soft regions: belly, chest, seat, thighs, upper_arms, calves (these are the default), flanks, back, forearms. `softer` makes a region softer than usual (up to about 1.7 was trained); it then swings more and hangs a little lower. `js/tissue.js` is the same for the browser, with nothing to install (its costly loops are WebAssembly, put together in `js/fast.js`); `Tissue(character).save("alex.tissue")` makes its file:

```js
import { Tissue } from './js/tissue.js';
const tissue = new Tissue(await (await fetch('alex.tissue')).arrayBuffer());
const offset = tissue.step(matrices, dt);   // J x 12 numbers as Character.matrices gives them -> metres for every point of the file
```

## From a web page, while it runs

Everything here is also at `https://dragonlord1998.github.io/NeuralBody/`, as it lies in this folder, a minute after every change. A page can load it from there without a copy or a build: `import { Tissue } from 'https://dragonlord1998.github.io/NeuralBody/js/tissue.js'`. The modules of Python run in Pyodide; those that measure a body need SciPy. `browser.json` says what there is to load. [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) takes its parts that way.

## Measured

On three bodies: Sam, a taller and heavier variant of Sam made by rule, and Alex, who has another build and another skeleton. `python tests/test_....py` prints these figures, `pytest tests` works too.

| What | Result |
| --- | --- |
| Joint torques against MuJoCo's inverse dynamics | 370 Nm the largest, 0.002 Nm the largest difference |
| Torque the muscles do not make (standing, squats, curls, twists, side bends, walking) | below 0.25 Nm in nine of ten moments, 0.4 Nm at worst; the squats need up to 131 Nm |
| Lever arms at rest | biceps 2.6 cm, up to 4.1 when bent; Achilles tendon 4.3; peroneus 3.0 (measured on specimens: 5.3 and 3.1); front of the knee 4.3 |
| Volume of a muscle over a whole curl | unchanged, while it gets 6 cm shorter |
| Skin above muscles and tendons | 7.9 mm down to 14.9 mm up |
| Air breathed in, against growth of the closed skin and of the lungs | 0.5, 1.5 and 2.6 litres: within 0.2 % on all three |
| Quiet breath | 15 a minute, 0.5 litres, diaphragm 13 to 24 mm, skin 6 to 8 mm |
| Breath at a fifth, half and all of the most a body can do for minutes | 22, 28 and 55 a minute of 1.0, 1.5 and 2.2 litres. How the air is shared between deeper and faster is our own choice |
| After fifteen minutes at 80 % | 40 breaths a minute of 2.1 litres, 17 of 0.6 two minutes later, calm again after five |
| Fifteen minutes at 80 % | 168 beats, core 37.9 °C, 0.35 litres of sweat an hour |
| Pressed skin is back after | 1.2 s, 2.4 s in the cold (measured on people: 1.0 to 1.2 s, 2.9 s) |
| Soft tissue, jumping | up to 91 mm on Alex, 28 mm on the heavier Sam; 3 s after landing it moves by less than 0.01 mm a step |
| Volume of the whole body while soft parts swing (jumping) | within 0.9 % on Alex, 0.6 % on the heavier Sam |
| Skin that turns over in a jump | at most 7 of 42,447 faces on Alex, none on the heavier Sam; it was 71 and 2 before the skin was evened out over 20 mm |
| Standing still | the chest hangs 17 mm lower than on a firm body on Alex, 2 mm on Sam; a belly made 1.6 times softer 2 to 3 mm |
| Python and browser version | the same to 0.001 mm |

**Soft tissue against the slow simulation.** Two movements the network did not learn from: jumping jacks, which are in no training clip, and running, quicker than in any of them. The error is the distance to the simulation as part of the movement of the soft skin (both root mean square; the skin moves by 3 to 4 mm on Sam and 18 to 20 mm on Alex). The simulation knows only the left half of a body. For the right side the whole body does the movement as in a mirror. The first number is the left side, the second the right one.

| | Springs alone | With the network |
| --- | --- | --- |
| Sam, jumping jacks | 44 and 44 % | 30 and 29 % |
| Heavier Sam, running | 37 and 38 % | 25 and 26 % |
| Alex, jumping jacks | 43 and 43 % | 22 and 25 % |
| Alex, running | 47 and 47 % | 23 and 25 % |
| Sam, jumping jacks, points 20 mm apart | 46 and 45 % | 37 and 33 % |
| Alex, jumping jacks, points 20 mm apart | 45 and 45 % | 26 and 32 % |

The 20 mm over which the skin is evened out were chosen on these same clips, out of four widths, as the widest that made no body worse; the network itself has not seen them.

The points are strewn at random. Before the skin was evened out, with seven nets of points (four 11 mm, three 20 mm apart) in all four cases, the network was between 23 and 37 % off and the springs between 38 and 49 %; the network was better on both sides every time.

**Time for one picture at 30 pictures a second** (two steps), in ms of one core of an Intel i3-8130U, a laptop processor of 2018. Quiet: little else was running. Busy: training and other work ran beside it.

| | Springs alone, quiet | With the network, quiet | With the network, busy |
| --- | --- | --- | --- |
| Soft tissue in the browser, points 11 mm apart | 6 | 13 | 41 |
| Soft tissue in the browser, points 20 mm apart | 3 | 5 | 20 |
| Soft tissue in Python, 11 mm | 5 | 11 | 25 |
| Soft tissue in Python, 20 mm | 1 | 3 | 9 |
| The whole `Body` in Python, 11 mm | | 15 | 26 |
| The whole `Body` in Python, 20 mm | | 10 | 15 |

The browser version was timed in Node.js, without drawing anything.

For a page that has more to do than this, take the points farther apart: `Tissue(character, apart=0.020).save("alex.tissue")`, or `Body(character, apart=0.020)`. `network=False` leaves the network out. Building a `Body` takes about 5 s.

## Training

The slow simulation (`train/simulate.py`) cuts the flesh between skin and bone into tetrahedra of a rubbery, nearly incompressible material and solves them implicitly, 120 steps a second, with a thin firm skin on top. It makes clips of squats, jumps, runs and random movement on Sam, a heavier Sam and Alex. The springs and the network (`train/train.py`) learn from them.

```sh
pip install torch
python train/simulate.py clips/ --minutes 60               # goes on where it stopped; 27 clips, 1 to 8 minutes each
python train/train.py clips/ --minutes 14                  # repeat as often as you like, the state is saved every minute
python train/train.py clips/ --minutes 120 --whole 240 --state clips/long.pt    # a longer training
cp clips/tissue.npz clips/springs.npz neuralbody/
python tests/test_tissue.py                                # is it better than the springs on both sides?
```

The network in this repo comes from 84 minutes of training, the springs alone from the state after 48 minutes, on one or two cores of the laptop above. They learned from 20 clips, 12 of Sam and the heavier Sam and 8 of Alex; four more were kept for testing. All movements are made by rules.

## Not there yet

- The network is still a quarter to a third of the movement away from the simulation. It is a little lopsided: the two sides of Alex differ by up to 7 points of a hundred, depending on how the points happen to lie.
- The volume of the body is not kept exactly while soft parts swing: up to 1.0 % off in the jumping test on Alex (the simulation itself: up to 0.4 %, in jumping jacks and running). The test allows 1.5 %.
- Soft parts do not touch each other or a chair: the simulation knows no contact. Deep folds of the belly are only roughly right.
- Only the feet carry weight. Somebody who sits, lies or leans needs torques from an engine (`body.step(..., torque=...)`).
- Hard landings ask for more than the knee muscles have; they are then all tensed, and the rest is missing.
- Turning the forearm, moving the shoulder blade, fingers and face have no muscles.
- Values are worked out for all points, also below painted clothes. Clothes do not keep heat or soak up sweat.
- The breath is drawn on the skin of the trunk only; the spine does not stretch.
- Only the soft tissue has a browser version. Muscles, breath and blood are Python; the demo page plays back what Python worked out.
- The dome of the diaphragm goes farther down in a full breath (40 to 72 mm for 1.5 litres) than most measurements on people.

## The Neural series

Seven repos that fit together. Each one is meant to work alone, and all of them will share one character format and one motion format.

| Repo | What it does |
| --- | --- |
| [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine) | Loads a character and moves it: balance, pushes, falls, getting up, blending, gaze, touch |
| **NeuralBody** (you are here) | Soft tissue, muscles, tendons, ribs and lungs, and how much blood and sweat reach the skin |
| [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders) | How a character looks: skin, eyes, lips, nails, hair, sweat and wetness |
| [NeuralMotion](https://github.com/DragonLord1998/NeuralMotion) | Turns text into animations that are cleaned, looped and ready to blend |
| [NeuralCloth](https://github.com/DragonLord1998/NeuralCloth) | Cuts, sews and simulates clothes: fabrics, zips, buttons, belts, straps, elastic |
| [NeuralHome](https://github.com/DragonLord1998/NeuralHome) | A furnished flat where a character can use everything |
| [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) | Puts all parts together in one app |

## Characters

Both come with [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine) and wear a short suit:

- **Alex**, by DragonLord1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The head is based on [GNM](https://github.com/google/GNM) by Google (Apache 2.0). The demo shows Alex.
- **Sam**, made from the body data of [MakeHuman](http://www.makehumancommunity.org) (CC0).

The soft-tissue network learned from simulated movements of both. No other character data belongs in this repo.

## Built on

Code: [NumPy](https://numpy.org) and [SciPy](https://scipy.org) (BSD), [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine) (Apache 2.0, with [MuJoCo](https://github.com/google-deepmind/mujoco), Apache 2.0, which also checks the torques in the tests), [PyTorch](https://pytorch.org) (BSD) for training. No code, model or mesh of others is copied here; all shapes under the skin are made by formula.

Facts and figures:

- Legs: pull, fibres and angles from the model of [Rajagopal et al. 2016](https://doi.org/10.1109/TBME.2016.2586891). Arms: volumes and cross-sections of [Holzbaur et al. 2007](https://doi.org/10.1016/j.jbiomech.2006.11.011). Trunk: lumbar model of M. Christophy, UC Berkeley 2010. Neck: [Roos et al. 2020](https://doi.org/10.1371/journal.pone.0219954). Ankle levers to compare with: [McCullough et al. 2011](https://doi.org/10.3113/fai.2011.0300)
- Ribs: [Luu et al. 2021](https://doi.org/10.1152/japplphysiol.01046.2020), pump and bucket handle in quiet and full breaths
- Sweat of each region: [Taylor and Machado-Moreira 2013](https://doi.org/10.1186/2046-7648-2-4). Highest heartbeat for an age: [Tanaka et al. 2001](https://doi.org/10.1016/s0735-1097(00)01054-8), and how it calms down: [Wang et al. 2006](https://doi.org/10.1109/iembs.2006.259568). Pressed skin: [Schriger and Baraff 1988](https://doi.org/10.1016/s0196-0644(88)80675-9). Warmth: the two-node model of Gagge, Fobelets and Berglund 1986
- Fat from height and weight: [Deurenberg et al. 1991](https://doi.org/10.1079/bjn19910073). Heat of tensed muscle: [Umberger et al. 2003](https://doi.org/10.1080/1025584031000091678)

Where the muscles run, how firm flesh is, how fat is spread and how strongly each place flushes are our own estimates. That goes for the chest too: 500 Pa (shear modulus) in front of the chest muscle is our choice, because published values lie far apart.

## Licence

The code is under the [Apache License 2.0](LICENSE). Models, anatomy and movements made by others keep their own licences, which are named next to the files.
