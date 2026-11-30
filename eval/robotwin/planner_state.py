"""Model-only CuRobo planner ownership and safe Newton trajectory updates.

The version binds reset after setup_demo and before the first policy reference,
observation or action. MotionGen.reset clears graph state and rewinds its private
generators; Torch's global episode seed alone does not rewind those generators.
This also restores the evidenced finetune BoundCost timing state from its first
post-warmup episode boundary. Within-episode cost updates remain unchanged.
Expert motion_gen_batch and qualification are outside this boundary.
"""
from importlib import import_module
import inspect
import math
from numbers import Real

import torch

from eval.robotwin.planner_kernels import LBFGS_KERNEL_VERSION, install_lbfgs_kernel, active_kernel_report

PLANNER_RESET_VERSION = 'curobo-model-planner-isolation-v5'
COST_RESET_VERSION = 'curobo-finetune-bound-cost-warmup-restore-v1'
UPDATE_BEST_VERSION = 'curobo-newton-update-best-snapshot-v1'


def snapshot_update_best(best_cost, best_q, best_iteration, current_iteration,
                         cost, q, d_opt: int, iteration: int,
                         delta_threshold: float = 1e-5, relative_threshold: float = .999):
    """Match the pinned kernel's gates without racing scalar and coordinate writes.

    Materialized snapshot/mask tensors remain immutable until all coordinates
    have been selected. Torch operations capture on the planner's CUDA stream;
    retained buffers keep their identities across optimization and graph replay.
    """
    previous_cost = best_cost.clone()
    mask = ((previous_cost-cost) > delta_threshold) & (cost < previous_cost*relative_threshold)
    best_q.copy_(torch.where(mask.reshape(-1, 1), q, best_q))
    best_iteration.copy_(torch.where(mask.reshape(-1), 0, best_iteration-1))
    best_cost.copy_(torch.where(mask, cost, previous_cost))
    return best_cost, best_q, best_iteration


def install_update_best():
    """Patch only Newton's imported alias, before model planner construction."""
    try:
        module = import_module('curobo.opt.newton.newton_base')
        alias = module.update_best
        if alias is not snapshot_update_best:
            signature = lambda fn: [(p.name, p.kind, p.default)
                for p in inspect.signature(fn).parameters.values()]
            if signature(alias) != signature(snapshot_update_best):
                raise ValueError('incompatible positional interface or thresholds')
            module.update_best = snapshot_update_best
    except Exception as error:
        raise RuntimeError('Model CuRobo Newton update_best installation failed') from error
    return UPDATE_BEST_VERSION


def install_model_planner():
    """Install both model aliases before environment construction/warmup/capture."""
    install_update_best()
    return install_lbfgs_kernel()


def _finetune_bound_costs(motion_gen):
    """Require the pinned finetune rollout boundary, deduplicating cost aliases."""
    costs = {}
    for rollout in motion_gen.finetune_trajopt_solver.get_all_rollout_instances():
        cost = rollout.bound_cost
        weight, dt = cost.smooth_weight, cost._dt
        if (not isinstance(weight, torch.Tensor) or not weight.is_floating_point()
                or weight.shape != (4,) or not torch.isfinite(weight).all()
                or isinstance(dt, bool) or not isinstance(dt, Real)
                or not math.isfinite(dt) or dt <= 0):
            raise ValueError('unsupported smooth_weight tensor or scalar _dt')
        costs.setdefault(id(cost), cost)
    if not costs:
        raise ValueError('no active finetune BoundCost objects')
    return tuple(costs.values())


def _cost_baseline(motion_gen):
    costs = _finetune_bound_costs(motion_gen)
    if not hasattr(motion_gen, '_jam_finetune_bound_cost_baseline'):
        # Stored on this same MotionGen for its process lifetime, never recaptured.
        motion_gen._jam_finetune_bound_cost_baseline = tuple(
            (cost, cost.smooth_weight, cost.smooth_weight.detach().clone(), cost._dt)
            for cost in costs)
    baseline = motion_gen._jam_finetune_bound_cost_baseline
    _validate_cost_baseline(costs, baseline)
    return baseline


def _validate_cost_baseline(costs, baseline):
    if tuple(id(cost) for cost in costs) != tuple(id(entry[0]) for entry in baseline):
        raise ValueError('finetune BoundCost objects changed after baseline capture')
    for cost, live, canonical, _ in baseline:
        if (cost.smooth_weight is not live or live.shape != canonical.shape
                or live.dtype != canonical.dtype or live.device != canonical.device):
            raise ValueError('finetune BoundCost smooth_weight buffer changed')


def reset_robot_planners(robot):
    """Reset each unique active arm MotionGen, or fail the model episode."""
    if import_module('curobo.opt.newton.newton_base').update_best is not snapshot_update_best:
        raise RuntimeError('Model CuRobo Newton update_best must be installed before planner setup')
    kernel = active_kernel_report()
    if getattr(robot, 'communication_flag', False):
        raise RuntimeError('Model planner reset requires in-process planners; remote planners are unsupported')
    motion_gens = {}
    for arm in ('left', 'right'):
        planner = getattr(robot, f'{arm}_planner', None)
        motion_gen = getattr(planner, 'motion_gen', None)
        if motion_gen is None or not callable(getattr(motion_gen, 'reset', None)):
            raise RuntimeError(f'{arm} planner requires callable MotionGen.reset(reset_seed=True)')
        motion_gens.setdefault(id(motion_gen), (arm, motion_gen))
    baselines = []
    for arm, motion_gen in motion_gens.values():
        try:
            baselines.append((arm, motion_gen, _cost_baseline(motion_gen)))
        except Exception as error:
            raise RuntimeError(f'{arm} planner finetune BoundCost snapshot failed') from error
    restored_costs = set()
    for arm, motion_gen, baseline in baselines:
        try:
            motion_gen.reset(reset_seed=True)
        except Exception as error:
            raise RuntimeError(f'{arm} planner MotionGen.reset(reset_seed=True) failed') from error
    for arm, motion_gen, baseline in baselines:
        try:
            _validate_cost_baseline(_finetune_bound_costs(motion_gen), baseline)
            with torch.no_grad():
                for cost, live, canonical, dt in baseline:
                    live.copy_(canonical)
                    cost._dt = dt
                    restored_costs.add(id(cost))
        except Exception as error:
            raise RuntimeError(f'{arm} planner finetune BoundCost restore failed') from error
    return dict(version=PLANNER_RESET_VERSION, update_best_version=UPDATE_BEST_VERSION,
                lbfgs_kernel_version=LBFGS_KERNEL_VERSION, lbfgs_kernel=kernel, reset_seed=True,
                cost_reset_version=COST_RESET_VERSION, unique_bound_costs=len(restored_costs),
                arms=['left', 'right'], unique_motion_gens=len(motion_gens))
