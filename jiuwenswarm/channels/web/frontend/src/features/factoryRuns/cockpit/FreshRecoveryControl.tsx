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
  const prior = campaign.recovery_receipt;
  if (!pause || campaign.status !== 'paused') return null;

  const checkOrResume = async () => {
    setPending(true);
    setError(false);
    try {
      if (preview) {
        const receipt = await cockpitApi.resumeFreshPause(preview, Boolean(prior));
        setRelease(receipt.release_id);
      } else {
        const check = await cockpitApi.previewFreshPause(campaign.campaign_id, Boolean(prior));
        if (
          check.campaign_id !== campaign.campaign_id ||
          check.task_id !== pause.task_id ||
          check.pause_id !== pause.pause_id ||
          check.iteration !== campaign.current_iteration ||
          check.previous_receipt_id !== prior?.receipt_id ||
          check.previous_release_id !== prior?.release_id ||
          (prior && !(check.node_id && check.dispatch_digest && check.prepared_sha256 && check.correction_sha256))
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
      {prior && <p>This task paused again after release {prior.release_id}.</p>}
      {campaign.follow_up_receipt ? (
        <p>Follow-up release {campaign.follow_up_receipt.release_id} was already used.</p>
      ) : release ? (
        <p role="status">Resume accepted · {release}</p>
      ) : (
        <>
          {preview && (
            <p data-testid="factory-runs-recovery-checkpoint">
              Resume task {preview.task_id} from pause {preview.pause_id} in {preview.wave_id}?
              <br />
              {prior && (
                <>
                  Verified runtime correction · {preview.node_id} · Dispatch <code>{preview.dispatch_digest}</code>
                  <br />
                </>
              )}
              Checkpoint <code>{preview.checkpoint}</code>
            </p>
          )}
          {error && (
            <p role="alert">
              {prior
                ? 'Follow-up unavailable. Check the runtime correction and refresh the paused campaign.'
                : 'Recovery unavailable. Refresh the campaign and check the pause before retrying.'}
            </p>
          )}
          <button
            type="button"
            className="ck-btn ck-btn-l1"
            data-testid={preview ? 'factory-runs-recovery-confirm' : 'factory-runs-recovery-preview'}
            disabled={disabled || pending}
            onClick={() => void checkOrResume()}
          >
            {prior ? (preview ? 'Confirm follow-up' : 'Review follow-up') : preview ? 'Confirm resume' : 'Review pause'}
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
