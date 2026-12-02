# GPSR on the real HSR

`demo.py` runs the demonstration in simulation. `real_demo.py` fetches the HSR world
from the running Giskard, adds the kitchen scene and sends the GPSR plans to Giskard.
It starts RoboKudo's object detection on the HSR camera and publishes speech as
`std_msgs/msg/String` on `/tts_text`.

## Before starting

1. Start the HSR, its ROS stack and Giskard with the `hsr_velocity` configuration.
   Localize the robot in the lab using the `apartment_master1` laser map. The kitchen
   model's pose is the fit used by the kitchen-to-sofa demonstration; check that it
   matches the current lab layout and localization before allowing motion.
2. On Toya, start the speech node in a terminal and leave it running:

   ```sh
   ssh administrator@toya
   ros2 run tts_example tts_node
   ```

   SSH requires a password on this setup. The demonstration checks that a subscriber
   on `/tts_text` is visible and stops if none is found. A visible subscriber does not
   prove that audio playback or gTTS's network connection works.
3. Configure the ROS environment on the computer running the demonstration so it can
   reach Giskard, Toya's speech node and the HSR head camera. The RoboKudo object
   detector and its model must be installed. The demo opens RoboKudo's views.
4. Put `plan-q4.gguf` in `~/Downloads`, or supply another path when calling `main`.
   The command is heard through the microphone unless a written instruction is passed.

The scene contains modeled people and objects at the positions defined in `demo.py`.
The instruction giver is the modeled person near the kitchen window; the initial drive
and return to `me` use that position, not a live person detection. Align the real
environment and person with the model before running. The detection pipeline searches
for objects, not people. Object positions can be corrected by the object search, but
an object to pick up must already exist in the world model.

## Start

From this directory, in the configured ROS environment:

```sh
python real_demo.py
```

For a written command, for example:

```sh
python -c 'from real_demo import main; main(instruction="Find the milk in the kitchen")'
```

The real HSR gripper and handover have not been verified with this demo. In particular,
the plan currently returns to the instruction giver for `give` but does not hand the
object over. Search, navigation, speech, perception, the reported search result and
grasping must each be checked with the actual robot and its ROS setup; the offline tests
do not establish that these hardware paths work.
