import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class DukeDataset(Dataset):
    def __init__(self, df, root_dir, patho_missing_value=-1):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.patho_missing_value = patho_missing_value
        self.patient_ids = self.df['PatientID'].astype(str).values
        self.y_m = self.df['MolSubtype'].values
        self.y_p = self.df['pathology'].values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]
        y_m = int(self.y_m[idx])
        y_p_raw = self.y_p[idx]
        y_p = self.patho_missing_value if pd.isna(y_p_raw) else int(y_p_raw)

        import os
        file_path = os.path.join(self.root_dir, f"{pid}.npz")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Missing file: {file_path}")

        data = np.load(file_path)
        img_stack = np.concatenate([data['peak'], data['sub']], axis=0)
        img_tensor = torch.from_numpy(img_stack).float()

        return img_tensor, torch.tensor(y_p, dtype=torch.long), torch.tensor(y_m, dtype=torch.long)
