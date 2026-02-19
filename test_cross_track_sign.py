"""
Test to verify the sign convention for cross-track error correction.
"""

import numpy as np
from pd_plus_controller import PDPlusController
from parameters import get_default_params

params = get_default_params()
controller = PDPlusController(params)

print("=" * 60)
print("CROSS-TRACK ERROR SIGN TEST")
print("=" * 60)

# Robot heading LEFT (psi=180°), but 1cm ABOVE the path
state_actual = np.array([0.0, 0.01, np.pi, 0.2, 0.0])  # 1cm above
state_ref = np.array([0.0, 0.0, np.pi, 0.2, 0.0])       # on path

print("\nRobot is 1cm ABOVE the path, heading left (180°)")
print("To get back to path, robot should turn RIGHT (clockwise, decrease psi)")

e_along, e_cross, e_psi, e_u1, e_u2 = controller.compute_errors(state_actual, state_ref)
print(f"\ne_cross = {e_cross*100:.2f} cm (positive = path is to body 'left')")

Kp_cross = controller.gains['Kp_cross']
tau_diff_cross = Kp_cross * e_cross
print(f"Kp_cross = {Kp_cross}")
print(f"tau_diff_cross = Kp_cross * e_cross = {tau_diff_cross:.4f} N·m")

if tau_diff_cross > 0:
    print("\n>>> PROBLEM: Positive tau_diff turns robot LEFT (away from path!)")
    print(">>> Kp_cross should be NEGATIVE to turn toward the path")
else:
    print("\nOK: Negative tau_diff turns robot RIGHT (toward path)")
