+++
authors = ["John C Hale"]
title = "Teaching AI to Race Sailboats"
date = "2027-01-01"
description = "Watch eight skippers race live in your browser: three I wrote by hand, and five that learned, by everything from PPO to neuroevolution."
math = false
draft = false
tags = [
    "reinforcement learning",
    "machine learning",
    "simulation",
    "sailing",
    "rust",
]
+++

A while back I used [Q-learning to sail one boat to one waypoint](/projects/sailing-route-optimization/). This is the follow-up: a full fleet race, with a start line, shifting wind, right-of-way rules, and seven other boats in the way. Three of the skippers below follow strategies I wrote by hand. The other five learned theirs.

<!--more-->

The race is being sailed in your browser as you watch, not played back from a recording. Press **New race** for a different one. The code is [on GitHub](https://github.com/H4L3ST0RM/sailboat-fleet-race).

{{< fleet-race >}}

**Reading the water:** the wind blows down from the top of the picture, and darker water means more of it. The pale wedge behind each boat is its dirty air, which slows anyone who sails into it. Click a boat in the list to follow it.

## The race

The boats are J/70s, and how fast they go at each angle to the wind comes from the class's published rating data. A sailboat can't point straight into the wind, so getting to the top mark (the *beat*) means zig-zagging, and every turn through the wind (a *tack*) costs speed. Coming back down is the *run*.

On top of that, the simulator has:

- **Wind that moves.** Bands of stronger and weaker wind drift down the course, its direction swings back and forth, and puffs come and go.
- **Right of way.** Port gives way to starboard, windward gives way to leeward, and boats get room at the marks. A foul costs two full penalty turns, and a third penalty of any kind gets you disqualified.
- **A real start.** Everyone circles behind the line for three minutes and tries to hit it at full speed as the gun goes off. Cross early and you have to go back.

## The skippers

| Skipper | How it got its strategy | Training |
|---|---|---|
| <span class="boat-name"><i style="background:#9887ef"></i>Old school</span> | Written by hand: a timed start, then shifts and stronger wind in moderation | None |
| <span class="boat-name"><i style="background:#d28e05"></i>Shift player</span> | Written by hand: tacks on even small wind shifts | None |
| <span class="boat-name"><i style="background:#0aac23"></i>Pressure hound</span> | Written by hand: goes looking for stronger wind | None |
| <span class="boat-name"><i style="background:#338ced"></i>CMA-ES</span> | Starts as Old school, then evolution tunes its five settings | 6,000 races, 3 min |
| <span class="boat-name"><i style="background:#e76624"></i>PPO</span> | Reinforcement learning, racing past copies of itself | 30,000 races, 61 min |
| <span class="boat-name"><i style="background:#e24d8b"></i>DQN</span> | Reinforcement learning, the deep version of Q-learning | 30,000 races, 96 min |
| <span class="boat-name"><i style="background:#00a888"></i>BC</span> | Behavioral cloning: copies a simple hand-written captain | 1,000 races, 4 min |
| <span class="boat-name"><i style="background:#eb6263"></i>Neuroevolution</span> | Evolves a whole neural network by trial and error | 50,000 races, 70 min |

PPO, DQN, BC, and Neuroevolution all use the same small neural network. Every five seconds (two before the start) it looks at 143 numbers (its speed, the wind around it, the next mark, the five nearest boats) and picks one of seven actions: hold, tack or gybe, point higher, point lower, ease the sails, hand the helm to the autopilot, or do a penalty turn.

The autopilot can hold a course and get around a mark, but for these four it never tacks or gybes. That call is always the network's.

Each skipper trained on its own, against the same two hand-written boats. They never met each other until the race-off.

## Who wins

I raced all eight against each other 300 times on the course they trained on, with the wind drawn at random. Scoring is like a real regatta: one point for first, two for second, and so on, so lower is better. Not finishing scores nine, and a disqualification scores ten.

| Skipper | Average points | Wins | Finished |
|---|---|---|---|
| PPO | 2.79 | 108 | 99% |
| CMA-ES | 3.11 | 83 | 100% |
| Pressure hound | 3.68 | 43 | 99% |
| Old school | 3.75 | 34 | 100% |
| Shift player | 4.37 | 24 | 99% |
| DQN | 5.22 | 5 | 85% |
| BC | 5.58 | 3 | 96% |
| Neuroevolution | 9.00 | 0 | 0.3% |

PPO started out knowing nothing and ended up beating every strategy I wrote.

The interesting part is *how*. In races against its training fleet, Old school tacked or gybed about 28 times per race. PPO did it 13 times. CMA-ES came at the problem from a completely different direction and landed on the same idea: it more than tripled how good a wind shift has to look before it will tack. Old school was turning too much.

Neuroevolution finished one race out of 300. It sails around with great enthusiasm, but evolving about 100,000 weights by trial and error takes far more than 50,000 races. I left it in because a method that doesn't work is a result too, and because it's fun to watch.

## Then I changed the course

Everyone trained on a single course: up, down, up, and back down to the finish. So I tried three they had never seen, 100 races each. These are average points again:

| Skipper | Triangle, heavy wind | M course, light wind | Extra mark and angled line, moderate wind |
|---|---|---|---|
| CMA-ES | **1.98** | **2.70** | **2.32** |
| Old school | 2.53 | 3.39 | 3.15 |
| Pressure hound | 2.70 | 3.26 | 2.54 |
| Shift player | 3.62 | 3.25 | 3.72 |
| PPO | 5.47 | 3.83 | 4.12 |
| BC | 5.78 | 5.27 | 5.67 |
| DQN | 7.89 | 7.28 | 8.98 |
| Neuroevolution | 9.00 | 9.00 | 9.00 |

The champion drops to fifth on all three. PPO got very good at one course, and some of what it learned was the course rather than the sailing. CMA-ES only had five settings to tune, on top of a strategy that already made sense anywhere, so there was much less for it to overfit.

It isn't a perfectly fair fight. The hand-written boats and CMA-ES get more help from the autopilot, which knows how to sail any course, while the networks have to work out the tacks and gybes themselves. But it's the same lesson as with any other model: doing well on the data you trained on doesn't tell you how you'll do somewhere new.

You can check it yourself. Pick **Triangle** and **Heavy** above, and watch PPO.

## How it runs in your browser

The simulator is written in Rust, which is what made it practical to train on tens of thousands of races on my own computer. For this page, the same code and the trained networks are compiled to WebAssembly. Your device sails the whole race in the first few seconds, while you're watching the start.

Each race comes from a seed, so **Copy link** gives you a link to the exact race you're watching.

The simulator, the training code, the notebooks, and the trained skippers are all in the [sailboat-fleet-race repo](https://github.com/H4L3ST0RM/sailboat-fleet-race).

## What I'd do next

- **Train on random courses.** The simulator can already generate them. I'd like to know whether PPO keeps its edge once it can't memorize the course.
- **Vary the size of the fleet.** PPO only ever trained with eight boats. In one-on-one races it finished just 1 of 40.
- **Give the learners a head start.** Starting PPO from the cloned network instead of from nothing should save a lot of training.
