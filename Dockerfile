FROM ubuntu:24.04

# Update and upgrade the system
RUN apt-get update && apt-get upgrade -y

# Install all the necessary dependencies
RUN DEBIAN_FRONTEND=noninteractive \
    TZ=Europe/ROME \
    apt-get install -y \
    autoconf \
    automake \
    build-essential \
    libtool \
    cmake \
    curl \
    git \
    python3 \
    python3-pip \
    python3-venv \
    zip \
    sudo

# Install Python dependencies
COPY config/requirements.txt /config/requirements.txt

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r /config/requirements.txt

# Environmental variables
ENV PATH="/opt/venv/bin:/usr/local/bin:$PATH"
ENV SYSTEMC_HOME=/opt/systemc-2.3.4
ENV LD_LIBRARY_PATH=/opt/systemc-2.3.4/lib
ENV SYSTEMC_AMS_HOME=/opt/systemc-ams-2.3.4

# ── SystemC 2.3.4 ────────────────────────────────────────────────────────────
# Expects the tarball already present in deps/ (avoids runtime downloads)
COPY deps/2.3.4.tar.gz /tmp/systemc-2.3.4.tar.gz

RUN mkdir -p /tmp/systemc-src \
    && tar -xzf /tmp/systemc-2.3.4.tar.gz -C /tmp/systemc-src --strip-components=1 \
    && mkdir -p /tmp/systemc-src/build \
    && cd /tmp/systemc-src/build \
    && cmake .. \
        -DCMAKE_INSTALL_PREFIX=/opt/systemc-2.3.4 \
        -DCMAKE_CXX_STANDARD=17 \
        -DBUILD_SHARED_LIBS=ON \
    && make -j"$(nproc)" \
    && make install \
    && ln -s /opt/systemc-2.3.4/lib /opt/systemc-2.3.4/lib-linux64 \
    && rm -rf /tmp/systemc-src /tmp/systemc-2.3.4.tar.gz

# ── SystemC-AMS 2.3.4 ─────────────────────────────────────────────────────────
COPY deps/systemc-ams-2.3.4.tar /tmp/systemc-ams-2.3.4.tar

RUN mkdir -p /tmp/systemc-ams-src \
    && tar -xf /tmp/systemc-ams-2.3.4.tar -C /tmp/systemc-ams-src --strip-components=1 \
    && cd /tmp/systemc-ams-src \
    && autoreconf -fiv \
    && ./configure \
        --prefix=/opt/systemc-ams-2.3.4 \
        --with-systemc=/opt/systemc-2.3.4 \
        --with-systemc-arch-suffix="" \
        CXXFLAGS="-std=c++17" \
    && make -j"$(nproc)" \
    && make install \
    && rm -rf /tmp/systemc-ams-src /tmp/systemc-ams-2.3.4.tar

# Update dynamic linker cache
RUN echo "/opt/systemc-2.3.4/lib" > /etc/ld.so.conf.d/systemc.conf \
    && echo "/opt/systemc-ams-2.3.4/lib" >> /etc/ld.so.conf.d/systemc.conf \
    && ldconfig