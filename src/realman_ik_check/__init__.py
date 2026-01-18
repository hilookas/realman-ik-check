from mr_urdf_loader import loadURDF
import modern_robotics as mr
import numpy as np
import math
from pathlib import Path

class IKChecker:
    def __init__(self):
        urdf_name = str(Path(__file__).parent.parent.parent / "lib" / "rllab_urdfs" / "RM75+gripper" / "RM75-B" / "urdf" / "RM75-B.no_visual.urdf")

        eef_link_name = "gripper_Right_2_Link"
        joint_names = [
            "joint_1",
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
            "joint_7",
        ]

        self.M, self.Slist, Blist, Mlist, Glist, robot = loadURDF(
            urdf_name,
            eef_link_name=eef_link_name,
            actuated_joint_names=joint_names
        )

        self.joint_limit_lower = []
        self.joint_limit_upper = []
        for joint_name in joint_names:
            joint = robot.joint_map[joint_name]
            self.joint_limit_lower.append(joint.limit.lower)
            self.joint_limit_upper.append(joint.limit.upper)

    def check(
        self,
        T_sd: np.ndarray,
    ) -> bool:
        for initial_guess in [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ]:
            theta_list, success = mr.IKinSpace(
                Slist=self.Slist,
                M=self.M,
                T=T_sd,
                thetalist0=initial_guess,
                eomg=0.001,
                ev=0.001,
            )

            if not success:
                print('Failed guess. Maybe EEF is out of range.')
                continue

            before_clip = theta_list
            if not ((self.joint_limit_lower <= theta_list) & (theta_list <= self.joint_limit_upper)).all():
                for i in [1, 2, 3, 4, 5]:
                    theta_list[i] = math.fmod(math.fmod(theta_list[i] + math.pi, 2*math.pi) + 2*math.pi, 2*math.pi) - math.pi

            # Check to make sure a solution was found and that no joint limits were violated
            ok = True
            for i, (p, mn, mx) in enumerate(zip(theta_list, self.joint_limit_lower, self.joint_limit_upper)):
                if not (mn <= p <= mx):
                    print(f"Joint #{i+1} reach limit, min: {mn}, max: {mx}, current pos: {p}")
                    ok = False
            if not ok:
                continue

            return True

        print('No valid pose could be found. Will not execute')
        return False


def main() -> None:
    checker = IKChecker()
    checker.check(np.array([
        [-1, 0, 0, .5],
        [0, 0, 0, 0.0],
        [0, 1, 1, .5],
        [0, 0, 0, 1]
    ]))

if __name__ == "__main__":
    main()