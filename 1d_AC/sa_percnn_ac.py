import os
import time
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.optim as optim

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
torch.set_default_dtype(torch.float32)

torch.manual_seed(66)
np.random.seed(66)

dxx_op = [
    [
        [-1 / 12, 4 / 3, -5 / 2, 4 / 3, -1 / 12],
    ]
]

derivative_t = [[[-1, 1, 0]]]


class Pi_block(nn.Module):
    def __init__(
        self, hidden_size=4, input_kernel_size=1, input_stride=1, input_padding=0
    ):
        super(Pi_block, self).__init__()
        self.input_kernel_size = input_kernel_size
        self.input_stride = input_stride
        self.input_padding = input_padding
        self.hidden_size = hidden_size
        self.dt = 0.005
        self.dx = 2.0 / 512
        np.random.seed(1234)

        self.Wh1_u = nn.Conv1d(
            in_channels=1,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh2_u = nn.Conv1d(
            in_channels=1,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh3_u = nn.Conv1d(
            in_channels=1,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh4_u = nn.Conv1d(
            in_channels=self.hidden_size,
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        # initialize filter's weight and bias
        self.filter_list = [
            self.Wh1_u,
            self.Wh2_u,
            self.Wh3_u,
            self.Wh4_u,
        ]

        self.init_filter(self.filter_list, 0.5)

    def init_filter(self, filter_list, c):
        for filter in filter_list:
            filter.weight.data.uniform_(
                -c * np.sqrt(1 / np.prod(filter.weight.shape[:-1])),
                c * np.sqrt(1 / np.prod(filter.weight.shape[:-1])),
            )
            if filter.bias is not None:
                filter.bias.data.fill_(0.0)

    def forward(self, u_prev):
        u_pad = torch.cat((u_prev[:, :, -2:], u_prev, u_prev[:, :, 0:2]), dim=2)
        u_res = self.Wh4_u(self.Wh1_u(u_pad) * self.Wh2_u(u_pad) * self.Wh3_u(u_pad))
        u_next = u_prev + self.dt * u_res
        return u_next


class PeRCNN(nn.Module):
    def __init__(
        self,
        init_state,
        hidden_size,
        input_kernel_size,
        input_stride,
        input_padding,
        steps=1,
    ):
        super(PeRCNN, self).__init__()
        self.init_state = init_state
        self.steps = steps
        self.pi_block = Pi_block(
            hidden_size, input_kernel_size, input_stride, input_padding
        )

    def forward(self):
        internal_state = self.init_state
        output_states = [self.init_state]
        for _ in range(self.steps):
            internal_state = self.pi_block(internal_state)
            output_states.append(internal_state)
        return output_states


class Conv1dDeriv(nn.Module):
    def __init__(self, DerFilter, resol, kernel_size):
        super(Conv1dDeriv, self).__init__()
        self.resol = resol
        self.kernel_size = kernel_size
        self.in_channels = 1
        self.out_channels = 1
        self.filter = nn.Conv1d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            1,
            padding=0,
            bias=False,
        )
        self.filter.weight = nn.Parameter(
            torch.FloatTensor(DerFilter), requires_grad=False
        )

    def forward(self, input):
        derivative = self.filter(input)
        return derivative / self.resol


class loss_gen(nn.Module):
    def __init__(self, dt=0.005, dx=2.0 / 512):
        super(loss_gen, self).__init__()
        self.dt = dt
        self.dx = dx
        self.deriv_t = Conv1dDeriv(derivative_t, self.dt, 3).cuda()
        self.deriv_xx = Conv1dDeriv(dxx_op, self.dx, 5).cuda()

    def forward(self, o):
        # Padding x axis due to periodic boundary condition
        o = torch.cat((o[:, :, -2:], o, o[:, :, 0:3]), dim=2)
        # time derivative
        out = o[:, :, 2:-2]
        u = out[0:-2, :, :]
        lenx, lent = out.shape[2], out.shape[0]
        o_conv1d = out.permute(2, 1, 0)
        u_t = self.deriv_t(o_conv1d)
        u_t = u_t.reshape(lenx, 1, lent - 2)
        u_t = u_t.permute(2, 1, 0)
        # spatial derivative
        u_xx = self.deriv_xx(o[0:-2, :, :])
        # residual
        f_u = u_t - 0.0001 * u_xx + 5 * u * (u * u - 1)
        return f_u


def save_model(model, model_name, save_path):
    """save the model"""
    torch.save(model.state_dict(), save_path + model_name + ".pt")


def load_model(model, model_name, save_path):
    """load the model"""
    model.load_state_dict(torch.load(save_path + model_name + ".pt"))


def inference(model):
    model.init_state = torch.tensor(init_state, dtype=torch.float32).cuda()
    output = model()
    output = torch.cat(tuple(output), dim=0)
    # Padding x axis due to periodic boundary condition
    output = torch.cat((output, output[:, :, 0:1]), dim=2)
    # calculate the relative L2 error
    u_pred = output.cuda()
    u_true = truth.cuda()
    u_error = torch.norm(u_pred - u_true, 2) / torch.norm(u_true, 2)
    return u_error


def choose_best_model(model, best_model):
    """choose the best model"""
    # Model do the inference
    u_error_m = inference(model)
    # best_model do the inference
    if best_model is None:
        best_model = PeRCNN(
            init_state,
            hidden_size,
            input_kernel_size,
            input_stride,
            input_padding,
            steps,
        ).cuda()
    u_error_b = inference(best_model)
    # choose the best model
    if u_error_m < u_error_b:
        save_model(model, "rcnn_o_best", save_path)
        load_model(best_model, "rcnn_o_best", save_path)
    else:
        pass
    return best_model


def train(model, ic, n_iters, loss_gene, learning_rate, save_path):
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=250, gamma=0.96)
    losses = []
    epoch = 0
    best_perform_iter = n_iters // 6 * 5
    best_model = None
    # self adaptive weights for time steps
    step = model.steps - 1
    x_num = 513
    # init_weight = [10 for _ in range(step // 8)]
    # init_weight.extend([1 for _ in range(step - step // 8)])
    init_weight = [[1 for _ in range(x_num)] for _ in range(step)]
    wei_u = torch.Tensor(init_weight)
    wei_u = wei_u.unsqueeze(1).cuda().requires_grad_(True)
    for epoch in range(n_iters):
        wei_u.grad = None
        optimizer.zero_grad()
        model.init_state = torch.tensor(ic, dtype=torch.float32).cuda()
        output = model()
        output = torch.cat(tuple(output), dim=0)
        f_u = loss_gene(output)
        # loss_u_t = torch.sum(torch.square(f_u), dim=(2))
        # np.save(
        #     save_path + "loss_u_t.npy",
        #     loss_u_t.detach().cpu().numpy() / (f_u.shape[2]),
        # )
        np.save(save_path + "wei_u.npy", wei_u.detach().cpu().numpy())
        # self adaptive weights for time steps
        w_loss_u = torch.sum(wei_u * torch.square(f_u))
        # loss_u = w_loss_u / (f_u.shape[2])
        # loss_u = w_loss_u / torch.sum(torch.ones_like(f_u))
        loss = w_loss_u
        loss.backward(retain_graph=True)
        losses.append(loss.item())
        optimizer.step()
        # the weight of time step is increased by the loss of the time step
        wei_u.data = wei_u.data + learning_rate * wei_u.grad
        scheduler.step()
        # print loss
        if epoch % 50 == 0:
            print(
                "[%d/%d %d%%] Epoch loss: %.15f, "
                % (epoch, n_iters, (epoch / n_iters * 100.0), loss.item())
            )
            for param_group in optimizer.param_groups:
                print("LR: ", param_group["lr"])
        # save model
        if epoch % 100 == 0:
            print("save model!")
            save_model(model, "rcnn_pde_o", save_path)
        if epoch >= best_perform_iter:
            best_model = choose_best_model(model, best_model)
            # save best model
            save_model(best_model, "rcnn_o_best", save_path)
    # save losses
    np.save(save_path + "losses.npy", np.array(losses))
    u_error = inference(best_model)
    return u_error


# define hyperparameters
input_kernel_size = 5
input_stride = 1
input_padding = 0
hidden_sizes = [4, 8, 16, 32, 64]
dt = 0.005
dx = 2.0 / 512
steps = 200
learning_rate = 1e-3
# n_iters = 12000
iters = [10, 3000, 5000, 7500, 10000, 12500, 15000]
# load data
path = "/home/ray/code/test/PDE/PeRCNN/ForwardSimulationOfPDEs/1d_AC/"
data_path = path + "data/"
U = sio.loadmat(data_path + "AC.mat")["uu"].transpose()
U = U[:, None, :]
init = 0
U0 = torch.tensor(U[init + 0 : init + 1, 0:1, :])
init_state = U0.cuda()
# for inference
truth = U
truth = torch.tensor(truth, dtype=torch.float32)
truth = torch.cat((truth, truth[:, :, 0:1]), dim=2)
truth = truth[init : init + steps + 1, :, :]
# training
for n_iters in iters:
    for hidden_size in hidden_sizes:
        save_path = path + "sa_percnn/model/n_iter%d/h%d/" % (n_iters, hidden_size)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        model = PeRCNN(
            init_state,
            hidden_size,
            input_kernel_size,
            input_stride,
            input_padding,
            steps,
        )
        model = model.cuda()
        loss_generator = loss_gen(dt, dx)
        start_time = time.time()
        u_error = train(
            model, init_state, n_iters, loss_generator, learning_rate, save_path
        )
        end_time = time.time()
        print("The training time is: ", (end_time - start_time))
        # save results
        with open(save_path + "results.txt", "w") as f:
            f.write("hidden_size: %d\n" % hidden_size)
            f.write("input_kernel_size: %d\n" % input_kernel_size)
            f.write("input_stride: %d\n" % input_stride)
            f.write("input_padding: %d\n" % input_padding)
            f.write("steps: %d\n" % steps)
            f.write("init_learning_rate: %.5f\n" % learning_rate)
            f.write("n_iters: %d\n" % n_iters)
            f.write("u_error: %.15f\n" % u_error)
            f.write("training time: %.15f\n" % (end_time - start_time))
