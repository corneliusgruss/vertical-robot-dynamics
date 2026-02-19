SLIDE 1:

Unlike floor robots, we're operating on a vertical surface where gravity is always pulling us down.

On top of that, we have friction from the eraser pressing against the board.

The wheels also can't slip sideways so this nonholonomic constraint limits how we can move.

To handle all of this, we derived the full equations of motion using Lagrangian mechanics.

SLIDE 2:

This physics model is what allows us to do feedforward control instead of just reacting to errors.

We use the model to calculate exactly how much torque we need to counteract gravity and friction which is the the feedforward part.

Then we add PD feedback on top to correct any remaining tracking errors.

This controller gets us position tracking error under two centimeters across the whole cleaning path.

Kaitlin will now cover task allocation.