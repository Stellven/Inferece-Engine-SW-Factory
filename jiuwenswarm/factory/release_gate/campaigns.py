"""Release persistence around the existing Cockpit continuous-run controller."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import fcntl
from pathlib import Path

from ..contract import atomic_json
from .contract import ACTIVE, GateError, campaign_id, read_object


@contextmanager
def lease(path):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GateError('pending', 'campaign_busy') from None
        yield


class ReleaseCampaigns:
    def __init__(self, root):
        self.wave_root = Path(root)
        self.root = self.wave_root / '.release-campaigns'

    def claim(self):
        return lease(self.root / '.active.lock')

    def path(self, sha):
        campaign_id(sha)
        return self.root / (sha + '.json')

    def save(self, campaign):
        release = campaign.get('release_gate')
        if release:
            atomic_json(self.path(release['m2_sha']), campaign)

    def read(self, sha):
        path = self.path(sha)
        if not path.exists():
            return None
        campaign = read_object(path)
        if campaign['status'] in ACTIVE:
            try:
                wave_id = campaign.get('wave_id')
                if not wave_id and isinstance(campaign.get('campaign_id'), str) and campaign['campaign_id']:
                    wave_id = f"gui-wave-{campaign['campaign_id']}-iter1"
                with ExitStack() as stack:
                    stack.enter_context(self.claim())
                    stack.enter_context(lease(self.wave_root / '.gui-wave.lock'))
                    if isinstance(wave_id, str) and wave_id and '/' not in wave_id and '\\' not in wave_id and '..' not in wave_id:
                        stack.enter_context(lease(self.wave_root / f'.gui-wave-{wave_id}.lock'))
                    campaign = read_object(path)
                    if campaign['status'] in ACTIVE:
                        campaign.update(status='failed', release_error='campaign_interrupted',
                                        error='Release campaign was interrupted before completion')
                        self.save(campaign)
            except GateError:
                pass
        return campaign

    def recent(self):
        paths = sorted(self.root.glob('*.json'), key=lambda path: path.stat().st_mtime, reverse=True)
        return [self.read(path.stem) for path in paths[:16]]
