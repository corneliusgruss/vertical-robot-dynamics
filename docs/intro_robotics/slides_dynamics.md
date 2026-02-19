# EK505 WIPERs - Control Slides
## Cornelius Gruss | ~60 seconds

---

## SLIDE 1: TRAJECTORY CONTROL

### Layout
- **Left (1/3 width):** Cleaning GIF (30 sec, full height)
- **Right:** Challenge + Approach bullet points

### Bullet Points
```
Challenge:
• Nonholonomic constraints
• Gravity + friction

Approach:
• Lagrangian mechanics
```

### Script (30 sec)

Unlike floor robots, we're operating on a vertical surface—gravity is always pulling us down.

On top of that, we have friction from the eraser pressing against the board.

The wheels also can't slip sideways—that's a nonholonomic constraint—which limits how we can move.

To handle all of this, we derived the full equations of motion using Lagrangian mechanics.

You can actually see those equations on the whiteboard here.

This physics model is what allows us to do feedforward control instead of just reacting to errors.

### Assets
- `demos/cleaning_demo.gif` (30 sec duration)

---

## SLIDE 2: PD+ CONTROLLER

### Layout
- **Left (1/2 width):** Figure-8 GIF (full height)
- **Right:** Solution bullet points

### Bullet Points
```
Solution:
• Model-based feedforward
• PD feedback
• < 2 cm tracking error
```

### Script (30 sec)

The result is what's called a PD-plus controller.

We use the model to calculate exactly how much torque we need to counteract gravity and friction—that's the feedforward part.

Then we add PD feedback on top to correct any remaining tracking errors.

Watch the torque bars on the right—you can see them adjusting as the robot's heading changes.

We also model the offset of the center of mass from the wheel axle, which contributes to the asymmetry you see here.

This controller gets us position tracking error under two centimeters across the whole cleaning path.

Kaitlin will now cover task allocation.

### Assets
- `demos/robot_control_demo.gif`

---

## TRANSITIONS

- **In (from Devin):** "Now, let's talk more about how this robot is controlled."
- **Out (to Kaitlin):** "Kaitlin will now cover task allocation."

---

## RUBRIC CHECKLIST

- [x] Technical contribution ("secret sauce"): Lagrangian derivation + PD+ controller
- [x] Simulations: Both GIFs demonstrate capabilities
- [x] Quantitative result: < 2 cm tracking error
- [ ] Risks/limitations: Saved for report (no time in 60 sec)
