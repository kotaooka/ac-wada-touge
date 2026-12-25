# Wada Pass for Assetto Corsa

English | [日本語](README.ja.md)

**Wada Pass (Tokyo side) as an Assetto Corsa track, built from Tokyo's public point cloud data.**

The road shape, gradient, width and the terrain around it come from the 0.25 m elevation data published by the Tokyo Metropolitan Government. You can drive from the top of the pass (about 690 m above sea level) down to the Jimba-Kogen-shita bus stop in Hachioji.

The real place: [see it on Google Maps](https://maps.app.goo.gl/gzvGzTCtqSuqiVud8)

![A misty bend in the cedar forest with guardrails and a mirror](docs/images/forest.jpg)

- Track name: Wada Pass (folder `ko_wada_pass`)
- Length: about 3.6 km in all, about 3.2 km timed
- Layouts: Downhill and Uphill, both timed from start to finish
- Summer scenery. The road is 3.5 to 5 m wide for most of its length, and it is hard for two cars to pass each other

## Install

1. Download `ko_wada_pass-<version>.zip` from the [latest release](https://github.com/kotaooka/ac-wada-touge/releases/latest)
2. Drag the zip onto Content Manager and press "Install"
   - To install by hand, copy the `content` folder in the zip over your Assetto Corsa folder
3. Choose "Wada Pass" in the track list

The track is also on [OVERTAKE](https://www.overtake.gg/downloads/wada-pass-tokyo-side.90060/).

If `content/tracks/ko_wada_pass` already exists, it is replaced.

## What you need

- Assetto Corsa 1.16.4
- Custom Shaders Patch 0.3.2-preview2 or later
- Sol or Pure (for night and weather)

## Data and accuracy

The track contains map data from two sources: Tokyo's point cloud data and OpenStreetMap. Elevation from the Geospatial Information Authority of Japan (GSI) was used only to check the result.

| Data | Used for |
|---|---|
| Tokyo Digital Twin Project point cloud data for the Tama area (0.25 m elevation grid, 27 sheets; point cloud and aerial photo, 13 sheets each; measured July 2022 to January 2023) | Road heights, road edges, terrain, tree positions and heights, positions of buildings |
| OpenStreetMap | The line the road search starts from, and bridge positions |
| GSI elevation tiles (1 m mesh) | Checking the road heights. Not in the track |

The road edges were found from the elevation data, not drawn by hand. The light blue lines are the edges that were found, and the orange dashed line is the OpenStreetMap line.

![Hillshade of the elevation data with the road edges and the OpenStreetMap line](docs/images/elevation-and-road.jpg)

The road was not widened. These are cross-sections of the elevation data, with the road surface of the track drawn over them.

![Cross-sections at 206 m, 1068 m and 2400 m](docs/images/cross-sections.png)

This is the height and the gradient from the pass to the foot. The bottom row is the difference from a separate survey, the GSI elevation (1 m mesh): within 0.12 m at 95 % of points.

![Elevation from the pass to the foot, gradient per 20 m, and the difference from the GSI elevation](docs/images/elevation-profile.png)

This is the aerial photo from the same Tokyo data, with the road edges of the track drawn over it. The numbers are metres from the pass.

![Aerial photo of the foot of the road with the road edges and distances](docs/images/aerial-and-road.jpg)

The position and size of the buildings and the car park come from the laser point cloud. The figure below shows the points at the pass from above, coloured by height above the ground. The green-to-yellow square is the roof of the tea house, and the blue marks in front of it are benches.

![Laser points at the pass seen from above, with the road edges](docs/images/point-cloud.jpg)

| Item | Value |
|---|---|
| Road length | 3,648 m |
| Height | 687 m to 326 m (a fall of 361 m) |
| Gradient (over 20 m) | 9.9 % on average, 17.7 % at the steepest |
| Width | 4.1 m at the median, 2.5 m at the narrowest |
| Road surface against Tokyo's 0.25 m grid | Within 0.06 m at 95 % of points. In the middle of the road, up to 0.38 m at a few places where the surface was smoothed. Near the edges, up to 2.1 m where the grid already shows the drop or the bank beside the road |
| Road surface against the GSI 1 m elevation | −0.04 m at the median, within 0.12 m at 95 % of points |
| Roadside objects (guardrails, retaining walls, mirrors, signs and so on) | 357. Of these, 300 were checked on photos and 55 were placed by estimate. The other 2 are not there in real life (road-closed signs at the end of the track) |

Each roadside object is listed in [`data/landmarks.csv`](data/landmarks.csv) with its kind, position and evidence. The file also has rows that shape the road and the slopes; the number above leaves them out. The numbers come from `tools/evidence.py` and `tools/check_road.py`.

## What is in the track

- Road surface: heights from the 0.25 m elevation data. Small bumps are smoothed a little so it is pleasant to drive
- Collisions: guardrails, retaining walls, slopes, buildings and signs. Where there is no guardrail, you can fall off the road
- Surfaces: asphalt (the patch marks are only painted on), kerbs, gratings (slippery, with a sound and a shake when you cross one), fallen leaves, gravel and grass verges
- Scenery: cedars and broadleaf trees, roadside weeds, stone walls, sprayed concrete and rockfall nets, guardrails, mirrors, signs, bridges, the tea shop, the monument and the gate at the top, and the village at the bottom
- AI: a driving line and an ideal line for both layouts
- Cars: up to 4 (the road is too narrow to overtake)
- Replay cameras: two sets (TV 1 is far, TV 2 is low and close)
- CSP: street lamps that light at night, RainFX, GrassFX, water, mist and VAO

<table>
<tr>
<td width="50%"><img src="docs/images/village.jpg" alt="The village at the bottom" width="100%"><br>The village at the bottom</td>
<td width="50%"><img src="docs/images/night.jpg" alt="A street lamp in the village at night" width="100%"><br>A street lamp in the village at night</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/hairpin.jpg" alt="A hairpin in the mist" width="100%"><br>A hairpin in the mist</td>
<td width="50%"><img src="docs/images/rain.jpg" alt="Rain" width="100%"><br>Rain</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/slope.jpg" alt="A hairpin near the top" width="100%"><br>A hairpin near the top</td>
<td width="50%"><img src="docs/images/summit.jpg" alt="The top of the pass" width="100%"><br>The top of the pass</td>
</tr>
</table>

### Wada Distance app

An app made for developing the track. It shows the distance from the top of the pass in metres and how far you are from the centre of the road, so that a place can be described as "the left side at 1074 m".

It comes as a separate zip (`wada_distance-<version>.zip`), and the track works without it. Install it the same way as the track, then turn on `wada_distance` in Content Manager under Settings, Assetto Corsa, Apps.

## Credits

| What | Source | Terms |
|---|---|---|
| Terrain, road surface, tree positions | Made from the Tokyo Digital Twin Project point cloud data for the Tama area (Tokyo Metropolitan Government) | CC BY 4.0 |
| Starting line of the road search, bridge positions | © OpenStreetMap contributors | ODbL 1.0 |
| Checking the road heights | GSI elevation tiles (Geospatial Information Authority of Japan) | Not in the track |
| Textures for ground, walls and bark, plant models | Poly Haven (listed in `src/wadatouge/assets.py`) | CC0 |
| Lettering on signs | Zen Maru Gothic, Noto Sans JP, Yuji Syuku, Yuji Boku, Klee One, Potta One, Yusei Magic (Google Fonts) | SIL Open Font License 1.1 |
| Checking positions and shapes | Mapillary photos (CC BY-SA; authors and dates are in `data/landmarks.csv`) | Looked at only. No such image is in the track |

- If you share or change the track, keep the Tokyo Metropolitan Government and OpenStreetMap credits

## Please drive responsibly

This track is for sim racing only. The real Wada Pass is a narrow public road used by residents, hikers and cyclists. On public roads, always obey traffic laws and drive safely.

## License

[MIT License](LICENSE) for the programs in this repository. This is an unofficial track and is not affiliated with Kunos Simulazioni.
