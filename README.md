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
- [x] **Soft tissue.** Points 11 mm apart on belly, chest, seat, thighs, upper arms and calves. Every point is a spring that is solved exactly, so nothing can run away; how fast it swings and how soon it calms down was learned from a slow, exact simulation. Tensed muscles make the tissue above them firmer. What lies in front of the ribs and the chest muscle counts as fat and gland, however deep it is: softer, slower, and it hangs by its own weight as far as a snug suit lets it.
- [ ] **A small network that corrects these springs** (24 numbers a point, numpy or browser). It is there (`network=True`), and on most bodies and sides it is much nearer to the simulation, but not yet on both sides of every body. So it is switched off until it is. See "Measured".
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
| After fifteen minutes at 80 % | 48 breaths a minute of 2.1 litres, calm again after about 15 minutes |
| Fifteen minutes at 80 % | 168 beats, core 37.9 °C, 0.35 litres of sweat an hour |
| Pressed skin is back after | 1.2 s, 2.4 s in the cold (measured on people: 1.0 to 1.2 s, 2.9 s) |
| Soft tissue, jumping | up to 78 mm on Alex, 20 mm on the heavier Sam; 3 s after landing it is still |
| Standing still | the chest hangs 13 mm lower than on a firm body on Alex, 2 mm on Sam; a belly made 1.6 times softer 3 to 4 mm |
| Python and browser version | the same to 0.001 mm |

**Soft tissue against the slow simulation.** Jumping jacks, a movement that is in no training clip. The error is the mean distance to the simulation as part of the mean movement (soft skin moves by 2.8 mm on Sam and 17.7 mm on Alex, root mean square). The simulation knows only the left half of a body; the right side of the whole body is held against its mirror image. "Strewn 0" are the points everybody gets, "strewn 5" is another random net of points. The left half of "strewn 0" is the net the network was trained on, the others are new to it.

| Left and right side | Sam, springs | Sam, network | Alex, springs | Alex, network |
| --- | --- | --- | --- | --- |
| Points 11 mm apart, strewn 0 | 46 and 46 % | 32 and 31 % | 43 and 44 % | 33 and **50** % |
| Points 11 mm apart, strewn 5 | 45 and 45 % | 30 and 31 % | 44 and 44 % | 29 and 33 % |
| Points 20 mm apart, strewn 0 | 49 and 50 % | 37 and 38 % | 45 and 45 % | 33 and 27 % |

The springs work the same on both sides of both bodies; the network does not, and depends on how the points happen to lie. That is why the springs are what you get.

**Time for one picture at 30 pictures a second** (two steps), in ms of one core of an Intel i3-8130U, a laptop processor of 2018. The laptop was busy with other work all the time; on a free one it was not measured, it should be less.

| | Springs | Network |
| --- | --- | --- |
| Soft tissue in the browser, points 11 mm apart | 18 | 41 |
| Soft tissue in the browser, points 20 mm apart | 10 | 20 |
| Soft tissue in Python, 11 mm | 8 | 25 |
| Soft tissue in Python, 20 mm | 3 | 9 |
| The whole `Body` in Python, 11 mm | 17 | 26 |
| The whole `Body` in Python, 20 mm | 11 | 15 |

For a page that has more to do than this, take the points farther apart: `Tissue(character, apart=0.020).save("alex.tissue")`, or `Body(character, apart=0.020)`. Building a `Body` takes about 5 s.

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

The springs in this repo come from 48 minutes of training, the network from the state after 31 minutes, on one or two cores of the laptop above. They learned from 20 clips, 12 of Sam and the heavier Sam and 8 of Alex; four more were kept for testing. All movements are made by rules.

## Not there yet

- The network is not better than plain springs everywhere (see above): on Alex's right side it was worse, 50 against 44 %.
- The volume of the body is not kept exactly while soft parts swing: up to 1.6 % off in the jumping test on Alex, 0.8 % on the heavier Sam (the simulation itself: up to 0.4 %, in jumping jacks and running on Alex). The limit in the test was widened from 1 to 2.5 % for this.
- With the network, some points of Alex's chest still moved by 0.06 mm a step 3 s after landing (0.001 mm with the springs). It dies away, but later than it should.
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

Where the muscles run, how firm flesh is, how fat is spread and how strongly each place flushes are our own estimates.

## Licence

The code is under the [Apache License 2.0](LICENSE). Models, anatomy and movements made by others keep their own licences, which are named next to the files.
