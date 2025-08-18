
celebahq_cfg1 = dict(dataset_type='CelebAHQ',
                     img_shape=(3, 512, 512),
                     dim=72,
                     n_embedding=512,
                     batch_size=6,
                     n_epochs=200,
                     l_w_embedding=1,
                     l_w_commitment=0.25,
                     lr=5e-5,
                     vqvae_path='./model_celebahq_0.pth',
                     gen_model_path='./gen_model_celebahq_2.pth')

cfgs = [celebahq_cfg1]


def get_cfg(id: int):
    return cfgs[id]
