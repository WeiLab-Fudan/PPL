"""
Base Trainer
=============

Shared training infrastructure: logging, checkpointing, evaluation.

Run directory structure:
    runs/
    └── YYYYMMDD_HHMMSS_xxxxxx_dw4/     # <timestamp>_<short_uuid>_<system>
        ├── config.json                  # full config
        ├── teacher/
        │   ├── config.json              # stage config
        │   ├── best.pt
        │   └── final.pt
        └── student/
            ├── config.json
            ├── best.pt
            └── final.pt

Usage:
    class MyTrainer(BaseTrainer):
        def train_epoch(self, epoch):
            ...
"""
import os
import json
import uuid
import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
from dataclasses import asdict, is_dataclass


class EMA:
    """
    Exponential Moving Average for model parameters.

    Maintains shadow copies of model parameters that are updated as:
        shadow = decay * shadow + (1 - decay) * param

    Supports warmup mode where decay increases gradually:
        decay_t = min(max_decay, (1 + step) / (warmup_steps + step))

    Usage:
        ema = EMA(model, decay=0.999, use_warmup=True)
        # In training loop:
        optimizer.step()
        ema.update()
        # For evaluation:
        ema.apply_shadow()  # Copy EMA weights to model
        evaluate(model)
        ema.restore()       # Restore original weights
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        use_warmup: bool = False,
        warmup_steps: int = 10,
    ):
        """
        Args:
            model: PyTorch model to track
            decay: EMA decay rate (max decay if warmup enabled)
            use_warmup: Enable warmup (decay increases from 0 to max)
            warmup_steps: Warmup parameter (higher = slower warmup)
        """
        self.model = model
        self.max_decay = decay
        self.decay = decay
        self.use_warmup = use_warmup
        self.warmup_steps = warmup_steps
        self.step = 0
        self.shadow = {}
        self.backup = {}

        # Initialize shadow parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def _get_decay(self) -> float:
        """Get current decay rate (with warmup if enabled)."""
        if self.use_warmup:
            # decay = min(max_decay, (1 + step) / (warmup_steps + step))
            # At step=0: decay ≈ 0.1 (fast update)
            # At step→∞: decay → max_decay (slow update)
            return min(
                self.max_decay,
                (1 + self.step) / (self.warmup_steps + self.step)
            )
        return self.decay

    def update(self):
        """Update shadow parameters after optimizer step."""
        decay = self._get_decay()
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = (
                    decay * self.shadow[name] +
                    (1 - decay) * param.data
                )
        self.step += 1

    def apply_shadow(self):
        """Apply EMA weights to model (for evaluation)."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name].clone()

    def restore(self):
        """Restore original weights after evaluation."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name].clone()
        self.backup = {}

    def state_dict(self) -> Dict:
        """Get EMA state dict for checkpointing."""
        return {
            'shadow': {k: v.cpu() for k, v in self.shadow.items()},
            'decay': self.decay,
        }

    def load_state_dict(self, state_dict: Dict):
        """Load EMA state dict from checkpoint."""
        device = next(self.model.parameters()).device
        self.shadow = {k: v.to(device) for k, v in state_dict['shadow'].items()}
        self.decay = state_dict['decay']

    def get_shadow_state_dict(self) -> Dict:
        """Get shadow weights as model state dict (for saving best model)."""
        return {k: v.clone() for k, v in self.shadow.items()}


def config_to_dict(config: Any) -> Dict:
    """Convert config to JSON-serializable dict."""
    if config is None:
        return {}

    def make_serializable(obj):
        """Recursively convert to JSON-serializable types."""
        if isinstance(obj, Path):
            return str(obj)
        elif isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [make_serializable(v) for v in obj]
        else:
            return obj

    if is_dataclass(config):
        return make_serializable(asdict(config))
    return dict(config) if hasattr(config, '__iter__') else {}


def create_run_dir(
    base_dir: Path,
    system_name: str,
    run_name: Optional[str] = None,
) -> Path:
    """
    Create run directory with standardized naming.

    Format: {timestamp}_{short_uuid}_{system_name}
    Example: YYYYMMDD_HHMMSS_xxxxxx_dw4

    Args:
        base_dir: base directory for runs (e.g., 'runs/')
        system_name: system name (e.g., 'dw4')
        run_name: optional custom run name (overrides auto-generated)

    Returns:
        Path to created run directory
    """
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    if run_name:
        run_dir = base_dir / run_name
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_uuid = uuid.uuid4().hex[:6]
        run_dir = base_dir / f"{timestamp}_{short_uuid}_{system_name}"

    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


class BaseTrainer:
    """
    Base trainer with shared infrastructure.

    Features:
    - Run directory with timestamp + uuid naming
    - Config JSON dump on checkpoint
    - SwanLab logging with full config
    - Stage-based subdirectory structure
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        config: Any = None,
        stage: str = 'train',
        device: str = 'cuda',
        run_dir: Optional[Path] = None,
        use_swanlab: bool = False,
        project_name: str = 'msampler',
        run_name: Optional[str] = None,
    ):
        """
        Args:
            model: PyTorch model
            optimizer: optimizer
            scheduler: optional learning rate scheduler
            config: configuration object (for logging)
            stage: training stage ('teacher', 'student', etc.)
            device: device for training
            run_dir: run directory (created automatically if None)
            use_swanlab: enable SwanLab logging
            project_name: SwanLab project name
            run_name: SwanLab run name (also used for run directory)
        """
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.stage = stage
        self.device = device

        # Run directory
        if run_dir is None:
            system_name = config.system.name if config and hasattr(config, 'system') else 'unknown'
            run_dir = create_run_dir(Path('runs'), system_name, run_name)

        self.run_dir = Path(run_dir)
        self.stage_dir = self.run_dir / stage
        self.stage_dir.mkdir(parents=True, exist_ok=True)

        # Save full config to run directory
        self._save_config()

        # Logging
        self.use_swanlab = use_swanlab
        self.logger = None
        self.run_name = run_name or self.run_dir.name

        if use_swanlab:
            self._setup_swanlab(project_name)

        # History
        self.history = []
        self.best_metric = float('inf')
        self.epoch = 0

        print(f"Run directory: {self.run_dir}")
        print(f"Stage directory: {self.stage_dir}")

    def _is_writer_process(self) -> bool:
        """Return whether this process owns shared trainer artifacts.

        TeacherTrainer exposes a boolean ``is_main_process`` before calling
        this initializer, while RWTBTrainer exposes it as a property backed by
        Accelerate.  The environment fallback also protects trainers that only
        attach their Accelerator after ``BaseTrainer.__init__``.
        """
        marker = getattr(self, 'is_main_process', None)
        if marker is not None:
            return bool(marker)
        rank = int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))
        return rank == 0

    @staticmethod
    def _atomic_json_write(path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        with open(temporary, 'w') as handle:
            json.dump(payload, handle, indent=2)
        os.replace(temporary, path)

    def _save_config(self):
        """Save config to JSON files."""
        if not self._is_writer_process():
            return
        config_dict = config_to_dict(self.config)

        # Save full config to run directory (only once)
        full_config_path = self.run_dir / 'config.json'
        if not full_config_path.exists():
            self._atomic_json_write(full_config_path, config_dict)

        # Save stage-specific config to stage directory
        stage_config_path = self.stage_dir / 'config.json'
        stage_config = {
            'stage': self.stage,
            'full_config': config_dict,
        }
        self._atomic_json_write(stage_config_path, stage_config)

    def _setup_swanlab(self, project_name: str):
        """Setup SwanLab logging with full config."""
        try:
            import swanlab
            import time
            from dotenv import load_dotenv

            # GPU ID-based delay to avoid concurrent SwanLab init
            # When multiple processes start in parallel with different CUDA_VISIBLE_DEVICES,
            # this spreads out the SwanLab API calls to avoid rate limiting/file lock contention
            cuda_visible = os.getenv('CUDA_VISIBLE_DEVICES', '0')
            try:
                gpu_id = int(cuda_visible.split(',')[0])  # Take first GPU if multiple
            except (ValueError, IndexError):
                gpu_id = 0
            delay = gpu_id * 1.5  # GPU 0: 0s, GPU 1: 1.5s, GPU 2: 3s, GPU 3: 4.5s
            if delay > 0:
                time.sleep(delay)

            load_dotenv()
            swanlab_key = os.getenv('SWANLAB_KEY')

            if swanlab_key:
                swanlab.login(api_key=swanlab_key)

                # Convert config to dict for swanlab
                config_dict = config_to_dict(self.config)

                # Add stage info
                config_dict['stage'] = self.stage
                config_dict['run_dir'] = str(self.run_dir)

                self.logger = swanlab.init(
                    project=project_name,
                    name=f"{self.run_name}_{self.stage}",
                    config=config_dict,
                )
                print(f"SwanLab: {project_name}/{self.run_name}_{self.stage}")
            else:
                print("Warning: SWANLAB_KEY not found, logging disabled")
                self.use_swanlab = False

        except ImportError:
            print("Warning: swanlab not installed, logging disabled")
            self.use_swanlab = False

    def log(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics to SwanLab."""
        if self.logger:
            self.logger.log(metrics, step=step)

    def save_checkpoint(
        self,
        filename: str = 'checkpoint.pt',
        extra: Optional[Dict] = None,
    ) -> Path:
        """
        Save training checkpoint to stage directory.

        Also updates config.json with checkpoint info.

        Args:
            filename: checkpoint filename
            extra: extra data to save

        Returns:
            Path to saved checkpoint
        """
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': self.epoch,
            'history': self.history,
            'best_metric': self.best_metric,
            'stage': self.stage,
            'run_dir': str(self.run_dir),
        }

        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        if self.config:
            checkpoint['config'] = config_to_dict(self.config)

        if extra:
            checkpoint.update(extra)

        path = self.stage_dir / filename
        temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)

        # Update stage config with checkpoint info
        self._update_stage_config(filename)

        return path

    def _update_stage_config(self, checkpoint_name: str):
        """Update stage config with checkpoint info."""
        if not self._is_writer_process():
            return
        stage_config_path = self.stage_dir / 'config.json'
        if stage_config_path.exists():
            with open(stage_config_path, 'r') as f:
                stage_config = json.load(f)
        else:
            stage_config = {}

        stage_config['last_checkpoint'] = checkpoint_name
        stage_config['epoch'] = self.epoch
        stage_config['best_metric'] = self.best_metric

        self._atomic_json_write(stage_config_path, stage_config)

    def load_checkpoint(self, path: Path) -> Dict:
        """Load training checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.epoch = checkpoint.get('epoch', 0)
        self.history = checkpoint.get('history', [])
        self.best_metric = checkpoint.get('best_metric', float('inf'))

        return checkpoint

    def train(self, n_epochs: int, eval_every: int = 100):
        """Main training loop. Subclasses must implement."""
        raise NotImplementedError("Subclasses must implement train()")

    def evaluate(self) -> Dict[str, float]:
        """Evaluation hook. Subclasses must implement."""
        raise NotImplementedError("Subclasses must implement evaluate()")

    def finish(self, final_checkpoint_name: Optional[str] = None):
        """Cleanup and finalize.

        Args:
            final_checkpoint_name: name of the final checkpoint to record in
                stage config. Defaults to 'final.pt' for backwards compat with
                existing TeacherTrainer / StudentTrainer call sites; RWTB
                passes 'rwtb_final.pt'.
        """
        self._update_stage_config(final_checkpoint_name or 'final.pt')

        if self.logger:
            self.logger.finish()

        print(f"Training complete. Checkpoints saved to: {self.stage_dir}")
