# SailingDataLakes

Source for [sailingdatalakes.com](https://sailingdatalakes.com) — machine
learning and applied math walkthroughs, written from first principles
(concept, math, and from-scratch implementation), plus side projects that
apply ML to things like sailing and baseball.

Each post/project starts as a Jupyter notebook, which gets converted to a
Hugo markdown page via `nbconvert`. The notebook is kept alongside the
generated page so the code is fully reproducible.

## Stack

- [Hugo](https://gohugo.io/) static site generator
- [hugo-coder](https://github.com/luizdepra/hugo-coder) theme (vendored as
  a git submodule under `themes/hugo-coder`)
- Content authored in Jupyter, converted with `nbconvert`
- Deployed to GitHub Pages via GitHub Actions on every push to `main`
  (see [`.github/workflows/hugo.yml`](.github/workflows/hugo.yml))

## Structure

```
content/
  posts/       ML/math walkthrough posts, one directory per post
  projects/    Side projects, one directory per project
  astronomy/   Overview plus five pages: Catalog, Planets, Deep Sky, Gallery, How
  _index.md    Homepage introduction
  about.md
  resume.md
static/        Static assets (images, robots.txt)
data/astronomy/          My photos, the 110 Messier objects, and the target lists
assets/astronomy/photos/ Every picture on the Astronomy pages
assets/css/site.css      The whole site's stylesheet
assets/js/astronomy.js   Photo window and Catalog filters
assets/js/fleet-race/    The live sailboat race: race.mjs (the race), main.js (the page)
assets/fleet-race/       race.wasm, the simulator and its trained networks, compiled
tests/                   Tests for the sailboat race
layouts/       The site's own templates, used in place of the theme's (theme is
               never edited directly — see below)
themes/hugo-coder/   Vendored theme, git submodule
```

Each post/project directory contains:
- the source `.ipynb` notebook (front matter lives in a raw cell at the top)
- the generated `index.md` (what Hugo actually renders)
- any plot images nbconvert produced, plus hand-supplied illustrations
  where relevant

## Running locally

```bash
git clone --recurse-submodules https://github.com/H4L3ST0RM/SailingDataLakes.git
cd SailingDataLakes
hugo server -D
```

`-D` includes draft content. The site is served at `http://localhost:1313`.

## Adding an astronomy photo

1. Put the picture in `assets/astronomy/photos/`.
2. Add an entry at the top of `data/astronomy/photos.yaml`:

```yaml
- image: jupiter.jpg
  title: Jupiter
  date: February 10, 2027
  caption: Best 900 of 3,000 frames.
  object: Jupiter        # M1 to M110, a planet or Moon; fills its Catalog square
  details:               # optional
    Exposure: 3,000 x 10 ms, gain 200
```

The Gallery, the Catalog and the "captured" counts all update from that entry,
and the target moves to "Captured" on the Planets or Deep Sky page. The comments
at the top of the file list every option.

## The live sailboat race

`content/projects/sailboat-fleet-race/` has no notebook. Its `fleet-race`
shortcode runs `race.wasm`, which is compiled from
[sailboat-fleet-race](https://github.com/H4L3ST0RM/sailboat-fleet-race)
(`tools/build_web.sh` there builds it and copies it here). After changing it or
`assets/js/fleet-race/`, run:

```bash
node --test tests/fleet-race.test.mjs
```

## Notes for contributors (i.e. future me)

- The `hugo-coder` theme is a **git submodule** — never edit files under
  `themes/hugo-coder/` directly, those changes won't be tracked. The site's look
  comes from `assets/css/site.css` and the templates in `layouts/`; the theme now
  only supplies a few small pieces, such as the analytics tag.
- Avoid short class names like `line`, `k` or `s` in the stylesheet: Hugo's code
  highlighter uses them too.
- Merging to `main` **is** the deploy — there's no separate release step.
