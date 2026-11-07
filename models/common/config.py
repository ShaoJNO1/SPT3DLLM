class ModelConfig:
    def __init__(self, args, dataset_config):
        self.dataset_config = dataset_config
        self.num_class = dataset_config.num_semcls

        # preencoder: Set Abstraction Layer
        self.in_channel = (3 * (int(args.use_color) + int(args.use_normal)) + 1 * int(args.use_height) +
                           128 * int(args.use_multiview))

        # P2SP：GreedyContourPriorPartition (L0) + kNN + SPT
        self.p2sp_reg = getattr(args, "p2sp_reg", [2e-2, 2e-2, 2e-2])
        self.p2sp_min_size = getattr(args, "p2sp_min_size", [5, 30, 90])
        self.p2sp_edge_weight_mode = getattr(args, "p2sp_edge_weight_mode", "unit")
        self.p2sp_edge_reduce = getattr(args, "p2sp_edge_reduce", "add")
        self.p2sp_k_isolated = getattr(args, "p2sp_k_isolated", 0)
        self.p2sp_knn = getattr(args, "p2sp_knn", 8)

        # position embedding
        self.pos_embed = 'fourier'

        # encoder
        self.enc_type = 'masked'
        self.enc_nlayers = 3
        self.enc_dim = 256
        self.enc_ffn_dim = 128
        self.enc_dropout = 0.1
        self.enc_nhead = 4
        self.enc_activation = 'relu'

        # decoder
        self.nqueries = 256
        self.dec_nlayers = 8
        self.dec_dim = 256
        self.dec_ffn_dim = 256
        self.dec_dropout = 0.1
        self.dec_nhead = 4

        # mlp heads
        self.mlp_dropout = 0.3

        ### Matcher
        self.matcher_giou_cost = 2.
        self.matcher_cls_cost = 1.
        self.matcher_center_cost = 0.
        self.matcher_objectness_cost = 0.

        ### Loss Weights
        self.loss_giou_weight = 10.
        self.loss_sem_cls_weight = 1.
        self.loss_no_object_weight = 0.25
        self.loss_angle_cls_weight = 0.1
        self.loss_angle_reg_weight = 0.5
        self.loss_center_weight = 5.
        self.loss_size_weight = 1.
