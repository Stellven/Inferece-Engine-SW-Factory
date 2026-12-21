import { useState } from 'react';
import { cockpitApi, type ContinuousRunCampaign, type FreshPausePreview } from './cockpitApi';

interface Props {
  campaign: ContinuousRunCampaign;
  disabled: boolean;
}

export function FreshRecoveryControl({ campaign, disabled }: Props) {
  const [preview, setPreview] = useState<FreshPausePreview>();
  const [release, setRelease] = useState<string>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(false);
  const pause = campaign.factory_pause;
  if (!pause || campaign.status !== 'paused') return null;

  const checkOrResume = async () => {
    setPending(true);
    setError(false);
    try {
      if (preview) {
        const receipt = await cockpitApi.resumeFreshPause(preview);
        setRelease(receipt.release_id);
      } else {
        const check = await cockpitApi.previewFreshPause(campaign.campaign_id);
        if (
          check.campaign_id !== campaign.campaign_id ||
          check.task_id !== pause.task_id ||
          check.pause_id !== pause.pause_id ||
          check.iteration !== campaign.current_iteration
        ) {
          throw new Error('The paused task changed.');
        }
        setPreview(check);
      }
    } catch {
      setPreview(undefined);
      setError(true);
    } finally {
      setPending(false);
    }
  };

  return (
    <div
      data-testid="factory-runs-recovery"
      data-variant={campaign.campaign_id}
      style={{ marginBottom: 12, overflowWrap: 'anywhere' }}
    >
      <strong>Factory paused</strong> · {campaign.campaign_id} · Iteration {campaign.current_iteration}
      {campaign.recovery_receipt ? (
        <p>This task paused again after release {campaign.recovery_receipt.release_id}. Review the new pause.</p>
      ) : release ? (
        <p role="status">Resume accepted · {release}</p>
      ) : (
        <>
          {preview && (
            <p data-testid="factory-runs-recovery-checkpoint">
              Resume task {preview.task_id} from pause {preview.pause_id} in {preview.wave_id}?
              <br />
              Checkpoint <code>{preview.checkpoint}</code>
            </p>
          )}
          {error && <p role="alert">Recovery unavailable. Refresh the campaign and check the pause before retrying.</p>}
          <button
            type="button"
            className="ck-btn ck-btn-l1"
            data-testid={preview ? 'factory-runs-recovery-confirm' : 'factory-runs-recovery-preview'}
            disabled={disabled || pending}
            onClick={() => void checkOrResume()}
          >
            {preview ? 'Confirm resume' : 'Review pause'}
          </button>
          {preview && (
            <button
              type="button"
              className="ck-btn ck-btn-ghost"
              data-testid="factory-runs-recovery-cancel"
              disabled={pending}
              onClick={() => setPreview(undefined)}
            >
              Cancel
            </button>
          )}
        </>
      )}
    </div>
  );
}
