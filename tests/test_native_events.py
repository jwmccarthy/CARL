import unittest
from collections.abc import Callable
from typing import Any

import torch as th

from carl import _carl


@unittest.skipUnless(th.cuda.is_available(), "requires a CUDA GPU")
class NativeEventTests(unittest.TestCase):

    def setUp(self) -> None:
        self.env = _carl.Env(
            n_sim=2,
            n_blue=1,
            n_orange=0,
            seed=7,
            frameskip=8,
            capture_events=True,
            capture_ball_touches=True,
        )
        self.actions = th.zeros((2, 1, 7), device="cuda")

    def tensor(self, getter: Callable[[], Any]) -> th.Tensor:
        owner = getter.__self__
        native = owner if isinstance(owner, _carl.EventState) else owner.events
        native.acquire(th.cuda.current_stream().cuda_stream)
        return th.from_dlpack(getter())

    def step(self) -> th.Tensor:
        self.env.step_continuous(self.actions)
        return self.tensor(self.env.events.get_car_flags)

    def set_car(
        self,
        position: tuple[float, float, float],
        velocity: tuple[float, float, float] = (0, 0, 0),
        rotation: tuple[float, float, float, float] = (0, 0, 0, 1),
    ) -> None:
        positions = th.tensor([[position]] * 2, device="cuda", dtype=th.float32)
        rotations = th.tensor([[rotation]] * 2, device="cuda", dtype=th.float32)
        velocities = th.tensor([[velocity]] * 2, device="cuda", dtype=th.float32)

        self.env.set_car(
            position=positions,
            rotation=rotations,
            velocity=velocities,
            angular_velocity=th.zeros((2, 1, 3), device="cuda"),
            demoed=th.zeros((2, 1), device="cuda", dtype=th.bool),
        )

    def set_ball(
        self,
        position: tuple[float, float, float],
        velocity: tuple[float, float, float] = (0, 0, 0),
    ) -> None:
        self.env.set_ball(
            position=th.tensor([position] * 2, device="cuda", dtype=th.float32),
            velocity=th.tensor([velocity] * 2, device="cuda", dtype=th.float32),
            angular_velocity=th.zeros((2, 3), device="cuda"),
        )

    def test_jump_is_accumulated_and_cleared_next_window(self) -> None:
        self.actions[..., -1] = 1
        flags = self.step()

        self.assertEqual(flags.shape, (2, 1))
        self.assertEqual(flags.dtype, th.int32)
        self.assertTrue(flags.is_cuda)
        self.assertEqual(((flags & _carl.EVENT_JUMP) != 0).tolist(), [[True], [True]])
        self.assertFalse((self.step() & _carl.EVENT_JUMP).any().item())

    def test_airborne_double_jump_and_dodge(self) -> None:
        for directional, event in ((0, _carl.EVENT_DOUBLE_JUMP), (1, _carl.EVENT_DODGE)):
            with self.subTest(directional=directional):
                self.env.reset()
                self.set_car((0, 0, 1000))
                self.actions[..., 1] = directional
                self.actions[..., -1] = 1
                flags = self.step()

                self.assertTrue(((flags & event) != 0).all().item())
                self.assertFalse((flags & _carl.EVENT_JUMP).any().item())
                self.assertEqual(((flags & event) != 0).sum().item(), 2)

    def test_reset_and_surface_baselines(self) -> None:
        flags = self.step()
        departures = _carl.EVENT_LEAVE_SURFACE
        self.assertFalse((flags & departures).any().item())

        self.set_car((0, 0, 1000))
        flags = self.step()
        self.assertFalse((flags & departures).any().item())

        self.env.reset()
        self.assertFalse(self.tensor(self.env.events.get_car_flags).any().item())
        self.assertFalse(self.tensor(self.env.events.get_ball_flags).any().item())

    def test_kickoff_ball_sleeps_at_replay_height_until_first_touch(self) -> None:
        self.env.reset()
        before = self.tensor(self.env.get_obs)[..., :9].clone()
        th.testing.assert_close(before[..., 2], th.full_like(before[..., 2], 92.75))
        self.assertEqual(_carl.BALL_KICKOFF_Z, 92.75)

        # No drift, gravity wake-up, or spurious touch during the first second.
        for _ in range(15):
            self.assertFalse((self.step() & _carl.EVENT_BALL_TOUCH).any().item())
        th.testing.assert_close(self.tensor(self.env.get_obs)[..., :9], before,
                                rtol=0, atol=1e-5)

        self.set_car((-300, 0, 17), (1000, 0, 0))
        touched = th.zeros((2, 1), device="cuda", dtype=th.bool)
        for _ in range(12):
            touched |= (self.step() & _carl.EVENT_BALL_TOUCH) != 0
            if touched.all().item():
                break

        self.assertTrue(touched.all().item())
        ball = self.tensor(self.env.get_obs)[..., :9]
        self.assertTrue(th.isfinite(ball).all().item())
        self.assertTrue((ball[..., 3] > 100).all().item())
        self.assertTrue((ball[..., 2] > 90).all().item())

        self.env.reset()
        th.testing.assert_close(self.tensor(self.env.get_obs)[..., :9], before,
                                rtol=0, atol=0)

    def test_surface_departure_is_accumulated_for_the_window(self) -> None:
        self.env.frameskip = 32
        self.step()
        self.actions[..., -1] = 1
        flags = self.step()
        left = self.tensor(self.env.events.get_car_surface_left)

        self.assertTrue(((flags & _carl.EVENT_LEAVE_SURFACE) != 0).all().item())
        self.assertTrue(((left & _carl.ARENA_FLOOR) != 0).all().item())

        self.actions.zero_()
        self.step()
        self.assertFalse(self.tensor(self.env.events.get_car_surface_left).any().item())

    def test_ball_floor_contact_changes(self) -> None:
        self.env.frameskip = 64
        self.set_ball((0, 0, 300), (0, 0, -1000))
        self.step()

        entered = self.tensor(self.env.events.get_ball_surface_entered)
        left = self.tensor(self.env.events.get_ball_surface_left)
        self.assertTrue(((entered & _carl.ARENA_FLOOR) != 0).all().item())
        self.assertTrue(((left & _carl.ARENA_FLOOR) != 0).all().item())

    def test_ball_touch_flags_share_existing_contact_records(self) -> None:
        self.env.frameskip = 24
        self.set_car((0, 0, 17))
        self.set_ball((-300, 0, 90), (1500, 0, 0))
        flags = self.step()
        surfaces = self.tensor(self.env.events.get_ball_touch_surfaces)

        self.assertEqual((surfaces != 0).tolist(), [[True], [True]])
        self.assertEqual(((flags & _carl.EVENT_BALL_TOUCH) != 0).sum().item(), 2)
        tick_surfaces = self.tensor(self.env.events.get_ball_touch_tick_surfaces)
        tick_speed = self.tensor(self.env.events.get_ball_touch_tick_speed)
        tick_before = self.tensor(self.env.events.get_ball_touch_tick_speed_before)
        self.assertEqual(tick_surfaces.shape, (24, 2, 1))
        self.assertEqual((tick_surfaces != 0).sum(dim=0).tolist(), [[1], [1]])
        self.assertTrue((tick_speed[tick_surfaces != 0] > 0).all().item())
        self.assertTrue((tick_before[tick_surfaces != 0] > 0).all().item())
        self.assertTrue((tick_speed[tick_surfaces == 0] == 0).all().item())

        self.assertEqual(surfaces.shape, (2, 1))
        pointer = surfaces.data_ptr()
        self.env.frameskip = 32
        resized = self.tensor(self.env.events.get_ball_touch_surfaces)
        self.assertEqual(resized.shape, (2, 1))
        self.assertEqual(resized.data_ptr(), pointer)
        self.assertFalse(resized.any().item())

    def test_wheels_first_approach_reaches_ball(self) -> None:
        # The wheels compress before the car's underside strikes the rising ball.
        self.set_car((0, 0, 1000), velocity=(0, 0, 250), rotation=(1, 0, 0, 0))
        self.set_ball((25, 0, 1092), velocity=(0, 0, 75))
        self.step()
        surfaces = self.tensor(self.env.events.get_ball_touch_surfaces)
        self.assertTrue(((surfaces & (1 << _carl.TOUCH_UNDERSIDE)) != 0).all().item())

    def test_flip_reset_restores_spent_jump(self) -> None:
        self.env.frameskip = 1
        self.set_car((0, 0, 1000))
        self.actions[..., -1] = 1
        self.assertTrue(((self.step() & _carl.EVENT_DOUBLE_JUMP) != 0).all().item())

        # Both bodies are falling; the inverted car is already moving away
        # from the ball when its extended wheels register the reset.
        self.actions.zero_()
        self.set_car((0, 0, 1000), velocity=(0, 0, -125), rotation=(1, 0, 0, 0))
        self.set_ball((8.75, 0, 1098), velocity=(0, 0, -100))
        flags = self.step()
        self.assertTrue(((flags & _carl.EVENT_FLIP_RESET) != 0).all().item())

        self.env.frameskip = 60
        self.assertFalse((self.step() & _carl.EVENT_FLIP_RESET).any().item())
        obs = self.tensor(self.env.get_obs)
        self.assertFalse(obs[..., _carl.OBS_EGO_ON_GROUND_INDEX].any().item())

        self.env.frameskip = 1
        self.actions[..., 1] = -1
        self.actions[..., -1] = 1
        self.assertTrue(((self.step() & _carl.EVENT_DODGE) != 0).all().item())

    def test_demo_is_captured_on_victim(self) -> None:
        env = _carl.Env(1, 1, 1, 7, frameskip=4, capture_events=True)
        env.set_car(
            position=th.tensor([[[-50, 0, 17], [50, 0, 17]]], device="cuda", dtype=th.float32),
            rotation=th.tensor([[[0, 0, 0, 1], [0, 0, 1, 0]]], device="cuda", dtype=th.float32),
            velocity=th.tensor([[[2300, 0, 0], [-2300, 0, 0]]], device="cuda", dtype=th.float32),
            angular_velocity=th.zeros((1, 2, 3), device="cuda"),
            demoed=th.zeros((1, 2), device="cuda", dtype=th.bool),
        )
        env.step_continuous(th.zeros((1, 2, 7), device="cuda"))
        flags = self.tensor(env.events.get_car_flags)

        self.assertEqual(((flags & _carl.EVENT_DEMOED) != 0).sum().item(), 1)

    def test_ceiling_body_contact_is_captured(self) -> None:
        self.env.frameskip = 8
        self.set_car((0, 0, 1000), velocity=(0, 0, 1000))
        self.assertFalse((self.step() & _carl.EVENT_CEILING_BODY_CONTACT).any().item())

        self.set_car((0, 0, 1980), velocity=(0, 0, 1000))
        flags = self.step()

        self.assertTrue(((flags & _carl.EVENT_CEILING_BODY_CONTACT) != 0).all().item())

    def test_goal_survives_autoreset(self) -> None:
        self.set_ball((0, 5300, 200))
        self.step()
        flags = self.tensor(self.env.events.get_ball_flags)
        sides = self.tensor(self.env.events.get_goal_side)

        self.assertTrue(((flags & _carl.EVENT_GOAL) != 0).all().item())
        self.assertEqual(sides.tolist(), [1, 1])
        self.assertEqual(((flags & _carl.EVENT_GOAL) != 0).sum().item(), 2)
        self.assertTrue(self.tensor(self.env.get_dones).all().item())

    def test_capture_does_not_change_physics(self) -> None:
        plain = _carl.Env(2, 1, 0, 7, frameskip=8)

        for _ in range(3):
            plain.step_continuous(self.actions)
            self.step()

        th.cuda.synchronize()
        expected = self.tensor(plain.get_state)
        actual = self.tensor(self.env.get_state)
        self.assertTrue(th.equal(expected, actual))

    def test_masked_restore_primes_contacts_without_emitting_events(self) -> None:
        from test_resets import reset_inputs

        env = _carl.Env(2, 1, 0, 7, frameskip=1,
                        capture_events=True, capture_ball_touches=True)
        values = reset_inputs(2, 1)
        values["car_demoed"].zero_()
        values["car_internal_state"].zero_()
        values["car_position"][:] = th.tensor([[[0., 0., 17.]]], device="cuda")
        values["ball_position"][:] = th.tensor([[100., 0., 100.]], device="cuda")
        values["ball_velocity"].zero_()
        before = self.tensor(env.get_state).clone()
        mask = th.tensor([True, False], device="cuda")
        env.apply_reset_state(**values, reset_mask=mask)
        th.cuda.synchronize()
        th.testing.assert_close(self.tensor(env.get_state)[1], before[1], rtol=0, atol=0)
        self.assertFalse(self.tensor(env.events.get_car_flags).any())
        self.assertFalse(self.tensor(env.events.get_ball_touch_surfaces).any())

        env.step_continuous(th.zeros((2, 1, 7), device="cuda"))
        th.cuda.synchronize()
        self.assertFalse(self.tensor(env.events.get_ball_touch_surfaces)[0].any())
        self.assertFalse(self.tensor(env.events.get_car_surface_contacted)[0].any())

    def test_speed_change_is_peak_tick_gain(self) -> None:
        single = _carl.Env(2, 1, 0, 7, frameskip=1, capture_events=True)
        position = th.tensor([[0, 0, 1000]] * 2, device="cuda", dtype=th.float32)
        velocity = th.tensor([[0, 0, -100]] * 2, device="cuda", dtype=th.float32)
        angular = th.zeros((2, 3), device="cuda")

        self.env.set_ball(position, velocity, angular)
        single.set_ball(position, velocity, angular)
        self.step()
        gains = []

        for _ in range(8):
            single.step_continuous(self.actions)
            gains.append(self.tensor(single.events.get_ball_speed_change).clone())

        peak = th.stack(gains).amax(dim=0)
        aggregate = self.tensor(self.env.events.get_ball_speed_change)

        th.testing.assert_close(aggregate, peak)
        self.assertTrue((aggregate > 0).all().item())
