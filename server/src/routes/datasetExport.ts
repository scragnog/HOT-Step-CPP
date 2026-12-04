// Stream a training dataset as a ZIP of its source files and manifest.
import { Router } from 'express';
import { getDataset } from '../services/training/datasetsRepo.js';
import { streamDatasetExport } from '../services/training/datasetExport.js';

const router = Router();

router.get('/datasets/:id/export', async (req, res) => {
  try {
    const dataset = getDataset(String(req.params.id));
    if (!dataset) { res.status(404).json({ error: 'Dataset not found' }); return; }
    await streamDatasetExport(dataset, res);
  } catch (err: any) {
    console.error('[Training] Dataset export failed:', err.message);
    if (!res.headersSent) res.status(500).json({ error: err.message });
    else res.destroy();
  }
});

export default router;
