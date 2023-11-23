import os
import time
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.optim as optim

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
torch.set_default_dtype(torch.float32)

torch.manual_seed(66)
np.random.seed(66)

# Discrete Laplacian operator (2D)
lapl_op = [
    [
        [
            [0, 0, -1 / 12, 0, 0],
            [0, 0, 4 / 3, 0, 0],
            [-1 / 12, 4 / 3, -5, 4 / 3, -1 / 12],
            [0, 0, 4 / 3, 0, 0],
            [0, 0, -1 / 12, 0, 0],
        ]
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
        self.dx = 0.2
        self.dt = 0.0125
        # Diffusion coefficient (assumed known)
        self.DA = torch.nn.Parameter(
            torch.tensor([0.2], dtype=torch.float32), requires_grad=True
        )
        self.DB = torch.nn.Parameter(
            torch.tensor([0.2], dtype=torch.float32), requires_grad=True
        )
        self.W_laplace = nn.Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=5,
            stride=self.input_stride,
            padding=0,
            bias=False,
        )
        self.W_laplace.weight.data = (
            torch.tensor(lapl_op, dtype=torch.float32) / self.dx**2
        )
        self.W_laplace.weight.requires_grad = False

        self.Wh1_u = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh2_u = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh3_u = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh4_u = nn.Conv2d(
            in_channels=self.hidden_size,
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        self.Wh1_v = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh2_v = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh3_v = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh4_v = nn.Conv2d(
            in_channels=self.hidden_size,
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        self.filter_list = [
            self.Wh1_u,
            self.Wh2_u,
            self.Wh3_u,
            self.Wh4_u,
            self.Wh1_v,
            self.Wh2_v,
            self.Wh3_v,
            self.Wh4_v,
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

    def forward(self, h_prev):
        h_pad = torch.cat((h_prev[:, :, :, -2:], h_prev, h_prev[:, :, :, 0:2]), dim=3)
        h_pad = torch.cat((h_pad[:, :, -2:, :], h_pad, h_pad[:, :, 0:2, :]), dim=2)
        u_prev = h_prev[:, 0:1, :, :]
        v_prev = h_prev[:, 1:2, :, :]
        u_res = self.DA * self.W_laplace(h_pad[:, 0:1, :, :]) + self.Wh4_u(
            self.Wh1_u(h_prev) * self.Wh2_u(h_prev) * self.Wh3_u(h_prev)
        )
        v_res = self.DB * self.W_laplace(h_pad[:, 1:2, :, :]) + self.Wh4_v(
            self.Wh1_v(h_prev) * self.Wh2_v(h_prev) * self.Wh3_v(h_prev)
        )
        u_next = u_prev + self.dt * u_res
        v_next = v_prev + self.dt * v_res
        h_next = torch.cat((u_next, v_next), dim=1)
        return h_next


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
        self.input_kernel_size = input_kernel_size
        self.input_stride = input_stride
        self.input_padding = input_padding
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


class Conv2dDeriv(nn.Module):
    def __init__(self, DerFilter, resol, kernel_size):
        super(Conv2dDeriv, self).__init__()
        self.resol = resol
        self.kernel_size = kernel_size
        self.in_channels = 1
        self.out_channels = 1
        self.filter = nn.Conv2d(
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
    def __init__(self, dt=0.0125, dx=0.2, dy=0.2):
        super(loss_gen, self).__init__()
        self.dt = dt
        self.dx = dx
        self.dy = dy
        self.deriv_x = Conv2dDeriv(lapl_op, self.dx * self.dy, 5).cuda()
        self.deriv_t = Conv1dDeriv(derivative_t, self.dt, 3).cuda()

    def forward(self, o):
        # Padding x axis due to periodic boundary condition
        o = torch.cat((o[:, :, :, -2:], o, o[:, :, :, 0:3]), dim=3)
        # Padding y axis due to periodic boundary condition
        o = torch.cat((o[:, :, -2:, :], o, o[:, :, 0:3, :]), dim=2)
        # time derivative
        out = o[:, :, 2:-2, 2:-2]
        u = out[0:-2, 0:1, :, :]
        v = out[0:-2, 1:2, :, :]
        lenx, leny, lent = out.shape[3], out.shape[2], out.shape[0]
        o_conv1d = out.permute(2, 3, 1, 0)
        o_conv1d = o_conv1d.reshape(leny * lenx, 2, lent)
        u_t = self.deriv_t(o_conv1d[:, 0:1, :])
        v_t = self.deriv_t(o_conv1d[:, 1:2, :])
        u_t = u_t.reshape(leny, lenx, 1, lent - 2)
        v_t = v_t.reshape(leny, lenx, 1, lent - 2)
        u_t = u_t.permute(3, 2, 0, 1)
        v_t = v_t.permute(3, 2, 0, 1)
        # spatial derivative
        lap_u = self.deriv_x(o[0:-2, 0:1, :, :])
        lap_v = self.deriv_x(o[0:-2, 1:2, :, :])
        # residual
        f_u = 0.1 * lap_u + (1 - u**2 - v**2) * u + (u**2 + v**2) * v - u_t
        f_v = 0.1 * lap_v - (u**2 + v**2) * u + (1 - u**2 - v**2) * v - v_t
        return f_u, f_v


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
    output = torch.cat((output, output[:, :, :, 0:1]), dim=3)
    output = torch.cat((output, output[:, :, 0:1, :]), dim=2)
    # calculate the relative L2 error
    u_pred = output[:, 0:1, :, :]
    u_true = truth[:, 0:1, :, :].cuda()
    v_pred = output[:, 1:2, :, :]
    v_true = truth[:, 1:2, :, :].cuda()
    u_error = torch.norm(u_pred - u_true, 2) / torch.norm(u_true, 2)
    v_error = torch.norm(v_pred - v_true, 2) / torch.norm(v_true, 2)
    return u_error, v_error


def choose_best_model(model, best_model):
    """choose the best model"""
    # Model do the inference
    u_error_m, v_error_m = inference(model)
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
    u_error_b, v_error_b = inference(best_model)
    # choose the best model
    if u_error_m < u_error_b and v_error_m < v_error_b:
        save_model(model, "rcnn_o_best", save_path)
        load_model(best_model, "rcnn_o_best", save_path)
    elif u_error_m + v_error_m < u_error_b + v_error_b:
        save_model(model, "rcnn_o_best", save_path)
        load_model(best_model, "rcnn_o_best", save_path)
    else:
        pass
    return best_model


def train(model, ic, n_iter, loss_gene, learning_rate, save_path):
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.96)
    losses = []
    losses_u = []
    losses_v = []
    epoch = 0
    best_perform_iter = n_iter // 6 * 5
    best_model = None
    # self adaptive weights for time steps
    step = model.steps - 1
    init_weight = [1 for _ in range(step)]
    wei_u = torch.Tensor(init_weight)
    wei_u = wei_u.unsqueeze(1).cuda().requires_grad_(True)
    wei_v = torch.Tensor(init_weight)
    wei_v = wei_v.unsqueeze(1).cuda().requires_grad_(True)
    for epoch in range(n_iter):
        wei_u.grad = None
        wei_v.grad = None
        optimizer.zero_grad()
        model.init_state = torch.tensor(ic, dtype=torch.float32).cuda()
        output = model()
        output = torch.cat(tuple(output), dim=0)
        f_u, f_v = loss_gene(output)
        loss_u_t = torch.sum(torch.square(f_u), dim=(2, 3))
        loss_v_t = torch.sum(torch.square(f_v), dim=(2, 3))
        np.save(
            save_path + "loss_u_t.npy",
            loss_u_t.detach().cpu().numpy() / (f_u.shape[2] * f_u.shape[3]),
        )
        np.save(
            save_path + "loss_v_t.npy",
            loss_v_t.detach().cpu().numpy() / (f_v.shape[2] * f_v.shape[3]),
        )
        np.save(save_path + "wei_u.npy", wei_u.detach().cpu().numpy())
        np.save(save_path + "wei_v.npy", wei_v.detach().cpu().numpy())
        # self adaptive weights for time steps
        w_loss_u = torch.sum(wei_u * loss_u_t)
        w_loss_v = torch.sum(wei_v * loss_v_t)
        loss_u = w_loss_u / (f_v.shape[2] * f_v.shape[3])
        loss_v = w_loss_v / (f_v.shape[2] * f_v.shape[3])
        losses_u.append(loss_u.item())
        losses_v.append(loss_v.item())
        loss = loss_u + loss_v
        losses.append(loss.item())
        loss.backward(retain_graph=True)
        optimizer.step()
        # the weight of time step is increased by the loss of the time step
        wei_u.data = wei_u.data + learning_rate * wei_u.grad
        wei_v.data = wei_v.data + learning_rate * wei_v.grad
        scheduler.step()
        # print loss
        if epoch % 250 == 0:
            print(
                "[%d/%d %d%%] Epoch loss: %.15f, "
                % (epoch, n_iter, (epoch / n_iter * 100.0), loss.item())
            )
            for param_group in optimizer.param_groups:
                print("LR: ", param_group["lr"])
        # save model
        if epoch % 100 == 0:
            print("save model!")
            save_model(model, "sa_rcnn_pde", save_path)
        if epoch >= best_perform_iter:
            best_model = choose_best_model(model, best_model)
            # save best model
            save_model(best_model, "rcnn_o_best", save_path)
    print(
        "[%d/%d %d%%] Epoch loss: %.15f, "
        % ((n_iter), n_iter, ((epoch + 1) / n_iter * 100.0), loss.item())
    )
    for param_group in optimizer.param_groups:
        print("LR: ", param_group["lr"])
    # save losses
    np.save(save_path + "losses.npy", np.array(losses))
    np.save(save_path + "losses_u.npy", np.array(losses_u))
    np.save(save_path + "losses_v.npy", np.array(losses_v))
    u_error, v_error = inference(best_model)
    return u_error, v_error


def save_model(model, model_name, save_path):
    """save the model"""
    torch.save(model.state_dict(), save_path + model_name + ".pt")


# define hyperparameters
input_kernel_size = 1
input_stride = 1
input_padding = 0
hidden_sizes = [4, 8, 16, 32]
dt = 10.0 / 800
dx = 20.0 / 100
dy = 20.0 / 100
steps = 401
learning_rate = 2e-3
n_iters = [3000, 5000, 7500, 10000]
path = (
    "/home/ray/code/test/PDE/PeRCNN/ForwardSimulationOfPDEs/2d_lambda_omega/sa_percnn/"
)
data_path = (
    "/home/ray/code/test/PDE/PeRCNN/ForwardSimulationOfPDEs/2d_lambda_omega/data"
)
UV = sio.loadmat(
    data_path + "/2d_lambda_omega/uv_2x1602x100x100_Euler_[dt=0.0125,HighOrderLap].mat"
)["uv"]
init = 0
U0 = UV[0:1, init : init + 1, :, :]
V0 = UV[1:2, init : init + 1, :, :]
h0 = torch.cat((torch.tensor(U0), torch.tensor(V0)), dim=1)
init_state = h0.cuda()
# for inference
truth = UV
truth = np.transpose(truth, (1, 0, 2, 3))
truth = torch.tensor(truth, dtype=torch.float32)
truth = torch.cat((truth, truth[:, :, :, 0:1]), dim=3)
truth = torch.cat((truth, truth[:, :, 0:1, :]), dim=2)
truth = truth[init : init + steps + 1, :, :, :]
# training
for n_iter in n_iters:
    for hidden_size in hidden_sizes:
        save_path = path + "model/n_iter%d/h%d/" % (n_iter, hidden_size)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        model = PeRCNN(
            init_state,
            hidden_size,
            input_kernel_size,
            input_stride,
            input_padding,
            steps,
        ).cuda()
        loss_generator = loss_gen(dt, dx, dy)
        start_time = time.time()
        u_error, v_error = train(
            model, init_state, n_iter, loss_generator, learning_rate, save_path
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
            f.write("n_iter: %d\n" % n_iter)
            f.write("u_error: %.15f\n" % u_error)
            f.write("v_error: %.15f\n" % v_error)
            f.write("training time: %.15f\n" % (end_time - start_time))
