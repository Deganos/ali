# Searching a room for humans

The HSR starts in the living room of the kitchen environment and searches the kitchen for
humans with `SearchRoomForHumansAction`. One human stands by the fridge and one by the oven.

## The action

`SearchRoomForHumansAction(room=…)` takes the room to search:

1. It drives to the middle of the room, around the furniture, with
   `PathPlanningNavigateAction`. Where something stands in the middle, it drives to the
   free place nearest to it instead.
2. It turns once around on the spot in steps of at most `heading_step`, 10° by default:
   36 steps. Each view shares most of the scene with the view before it.
3. After every step it stands still for `pause_at_each_heading`, then asks RoboKudo its
   `query`, a human by default. A heading where RoboKudo reports nothing is no failure.

```python
search = SearchRoomForHumansAction(
    room=world.get_semantic_annotation_by_name("kitchen"),
    obstacle_clearance=0.25,
)
```

With `query=None` it only drives and looks around, without asking RoboKudo.

## In this demo

The demo runs RoboKudo's `human_tracking` analysis engine
(`AnalysisEngineModule.HUMAN_TRACKING`):

- Its `HumanAndPoseAnnotator` follows every person from view to view with the BoT-SORT
  tracker and gives each one a track number.
- Its belief state remembers each person once per track number, so a person seen in many
  views is still one person.
- A view where a person is cut off at the left or right edge of the image misses part of
  the person, so it gives no position: a person is remembered only once it is wholly in
  view, and is not moved by such views later.

After the search the demo asks RoboKudo to recall every person and prints the answer:

```
Remembered persons:
[
  {
    "id": 1,
    "entity_type": "person",
    "position": {"x": 0.08, "y": -1.15, "z": 0.81},
    ...
```

Positions are in `map`, the origin of the simulated world.

| Run | What you see |
|---|---|
| `python demo.py` | The MuJoCo viewer and the RoboKudo windows. |
| `python test_demo.py` | Only the motion, without a viewer and without RoboKudo, as in CI. |

## Following persons in other pipelines

The tracker is a parameter of `HumanAndPoseAnnotator`, off by default:

```python
from robokudo.annotators.human_and_pose import HumanAndPoseAnnotator, Tracker

descriptor = HumanAndPoseAnnotator.Descriptor()
descriptor.parameters.tracker = Tracker.BOT_SORT  # or Tracker.BYTE_TRACK
```

Each followed person then carries a `TrackAnnotation` with its track number.

> **Note:** a tracker follows persons only through views that overlap. Turning once around,
> the robot sees the first person again at the end under a new track number. That person is
> still one person if it is seen less than 0.5 m from where it was remembered
> (`person_match_distance` of the engine): the position seen of one person spreads by up to
> about 0.4 m from view to view, since the depth behind the person counts in.
