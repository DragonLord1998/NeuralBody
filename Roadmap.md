# Roadmap of NeuralBody

**Status on 30 December 2026:** works, online: soft tissue that gives way to arms, furniture and carried things, muscles, breath, heartbeat, blushing and sweat on a web page.

This list is brought up to date whenever something of it goes online. "Done" means: tested and online.

## Done

- [x] Soft tissue that hangs and swings, softer or firmer at any time
- [x] Muscles that bulge with effort, as thick as in people, with grooves that show under the skin
- [x] Ribs and lungs that breathe, faster with effort
- [x] Heartbeat, redness and sweat from the same effort
- [x] Whoever sits or lies is carried by what is under them
- [x] All of it in a worker of its own, on a page
- [x] Soft tissue for the fuller Alex; the page finds the right file by itself, for the character before as well
- [x] The file of the fuller Alex is strewn the way that comes nearest to the simulation: 34 and 33 % off on the two sides instead of 33 and 42
- [x] Contact: chest, hips and seat give way to the character's own arms, the floor, furniture and carried things, keep their volume and come back (a page has to say what there is)
- [x] Contact lies still on whoever rests, tested with moments from the flat of NeuralStudio; a cushion presses only lightly, and nothing presses further than flesh can give way
- [x] A demo in the browser: movement, effort, softness, muscles, breath, heartbeat, blushing and sweat on Alex and Sam ([demo](https://dragonlord1998.github.io/NeuralBody/))
- [x] What somebody wears carries the flesh: in a jog the chest swings half as far as before and keeps its shape
- [x] Arms keep clear of the side of the chest while Alex walks and in the movements made for them: the movement changed, not the flesh (NeuralCharacterEngine, NeuralMotion)
- [x] A page where a cube pushes Alex: physics, 132 muscles that keep the balance, steps, falls, a switch that shows the muscles ([page](https://dragonlord1998.github.io/NeuralBody/push/))
- [x] Alex in 250,000 solid blocks of bone, muscle, fat, gland and organs, with the ligaments of the breasts, ready for a slow simulation; a switch on the page with the cube shows them, cut open
- [x] Alex's breasts hang 6 cm lower, as such flesh does in the slow simulation
- [x] A slow simulation of the chest on the solid blocks: glass, arms, twist, run, hop, lean; its skin gets firmer as it stretches ([page](https://dragonlord1998.github.io/NeuralBody/chest/))
- [x] The same slow simulation for belly, seat and thighs, with bones that move against each other: walk, jog, jump, squat, sitting down ([page](https://dragonlord1998.github.io/NeuralBody/chest/), "Belly, seat, thighs"); its muscles pull as hard as the movement needs
- [x] Two small networks that copy the slow simulation 60 times a second: chest 0.4 mm off, belly, seat and thighs 1.2 mm off, on movements they never saw ([page](https://dragonlord1998.github.io/NeuralBody/chest/), "Learned")
- [x] Both networks move the flesh of the whole Alex on every page, driven by bones and muscles; the muscles of the pages keep their lever behind a bent hip and press the feet sideways

## In progress

- [ ] Push Alex: stay up under harder shoves (at present 25 of 32 at 90 N for 0.2 s, 12 of 32 at 120 N). At 90 N the falls that are left come from the steps after the first one
- [ ] Push Alex: get up from the floor by muscles alone. From kneeling it works in most tries, from a real fall not yet
- [ ] A small network for soft tissue that is pressed, by the own arms, by things and by tight clothes. Its teacher, an exact simulation that is compared with pictures of how flesh hangs, how a tight dress presses it and how it swings after a hop, works for one standing body. Next come the examples to learn from; no training has begun

## Next

- [ ] The two networks taught with quick spins and with thighs turned in and out: on a real dance they are 1.0 mm (chest) and 3.2 mm (belly, seat, thighs) off, about 2.5 times as much as on the other movements
- [ ] The two networks for Sam too; and taught with glass, arms, chairs and a strap
- [ ] Teach springs and network anew with simulations of the present Alex, and with many ways to strew the points, so that it does not depend on luck. One number of a place (how soft it is further down the limb) must then keep its sign in the mirrored half of the training; so far it is turned round there
- [ ] The character's own hands press in as well: tried, and not good enough yet. Folded hands lie deeper than flesh can give way, so the movement has to keep them out first
- [ ] More points in the bust: about 28 mm lie between them now, which is too coarse for the edge of a tight neckline or a seam
- [ ] Only one file for Alex again, once nobody loads the character from before any more
- [ ] Smaller networks for slower devices (planned, no training has begun)
- [ ] Contact that stays below half a millisecond

What is known not to work well yet stands in the [README](README.md).
