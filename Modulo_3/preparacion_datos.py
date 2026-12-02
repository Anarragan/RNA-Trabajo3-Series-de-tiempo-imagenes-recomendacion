import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import (
    USERS_FILE, HISTORY_FILE, REVIEWS_FILE, DEST_FILE,
    FIGURAS_DIR, RESULTADOS_DIR, SEED, RATING_UMBRAL
)

def cargar_y_particionar():
    # 1. Cargar las 4 tablas
    users = pd.read_csv(USERS_FILE).sort_values("UserID").reset_index(drop=True)
    history = pd.read_csv(HISTORY_FILE)
    reviews = pd.read_csv(REVIEWS_FILE)
    dest = pd.read_csv(DEST_FILE).sort_values("DestinationID").reset_index(drop=True)

    # 2. Consolidar interacciones (History + Reviews)
    h = history[['UserID', 'DestinationID', 'ExperienceRating']].rename(
        columns={'ExperienceRating': 'Rating'}
    )
    h['Fuente'] = 'History'

    r = reviews[['UserID', 'DestinationID', 'Rating']].copy()
    r['Fuente'] = 'Review'

    inter = pd.concat([h, r], ignore_index=True)
    pares_unicos = inter.drop_duplicates(subset=['UserID', 'DestinationID']).copy()

    # 3. Mapeo contiguo de índices (0 a N-1)
    user2idx = {uid: i for i, uid in enumerate(users['UserID'])}
    dest2idx = {did: i for i, did in enumerate(dest['DestinationID'])}
    pares_unicos['u_idx'] = pares_unicos['UserID'].map(user2idx)
    pares_unicos['i_idx'] = pares_unicos['DestinationID'].map(dest2idx)

    # 4. Partición Leave-One-Out sobre interacciones positivas (Rating >= 3)
    positivos = pares_unicos[pares_unicos['Rating'] >= RATING_UMBRAL].copy()
    train_rows, val_rows, test_rows = [], [], []

    for u_idx, group in positivos.groupby('u_idx'):
        group = group.sample(frac=1.0, random_state=SEED + int(u_idx))
        if len(group) >= 3:
            test_rows.append(group.iloc[0:1])
            val_rows.append(group.iloc[1:2])
            train_rows.append(group.iloc[2:])
        elif len(group) == 2:
            test_rows.append(group.iloc[0:1])
            train_rows.append(group.iloc[1:])
        else:
            train_rows.append(group)

    train_df = pd.concat(train_rows, ignore_index=True)
    val_df = pd.concat(val_rows, ignore_index=True)
    test_df = pd.concat(test_rows, ignore_index=True)

    print("=== PARTICIÓN DE INTERACCIONES POSITIVAS (Rating >= 3) ===")
    print(f"Total positivos: {len(positivos)}")
    print(f"Train:           {len(train_df)} interacciones ({train_df['u_idx'].nunique()} usuarios)")
    print(f"Validación:      {len(val_df)} interacciones ({val_df['u_idx'].nunique()} usuarios)")
    print(f"Prueba (Test):   {len(test_df)} interacciones ({test_df['u_idx'].nunique()} usuarios)")


    pares_train = set(zip(train_df['u_idx'], train_df['i_idx']))
    pares_val = set(zip(val_df['u_idx'], val_df['i_idx']))
    pares_test = set(zip(test_df['u_idx'], test_df['i_idx']))

    assert not (pares_train & pares_val)
    assert not (pares_train & pares_test)
    assert not (pares_val & pares_test)

    print("Verificación: no existen interacciones repetidas entre conjuntos.")

    return {
        "users": users,
        "dest": dest,
        "inter": pares_unicos,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "n_users": len(users),
        "n_items": len(dest),
        "total_user_activity": pares_unicos.groupby('u_idx').size().reindex(range(len(users)), fill_value=0).to_dict()
    }

if __name__ == "__main__":
    cargar_y_particionar()